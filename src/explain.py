"""Projections with a plain-English breakdown of what drives each one.

    python src/explain.py                          # top players for the next week
    python src/explain.py --team DET               # one team
    python src/explain.py --player "Gibbs"         # one player (name search)
    python src/explain.py --pos WR --top 15
    python src/explain.py --season 2025 --week 10  # look back at a played week

For every player you get: a projection (if he plays), a floor and ceiling (10th and
90th percentile outcomes), the baseline for a typical player at his position, and the
factors that move the projection up or down for THIS matchup, each with a point value.
The factor values add up exactly to (projection - baseline).
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import scoring
from features import FACTOR_GROUPS, build_features
from content import DETAILED, SIMPLE, factor_sentence, range_sentence, summary_sentence
from modeling import eval_mask, shapley_groups

SHOW_TOP = 6          # factors shown with detail per player
MIN_EFFECT = 0.3      # smaller effects are lumped into "other factors"


def describe(group, r, neutral, level=DETAILED):
    """One line saying what the factor looks like for this player this week.
    level: content.SIMPLE (plain words) or content.DETAILED (default, used by the CLI).
    The wording itself lives in content.py."""
    c = r.get("c_" + group)
    c = None if c is None or pd.isna(c) else float(c)
    return factor_sentence(group, r, level, c, neutral)


def summary_line(r, contrib_cols, level=DETAILED):
    contribs = {c[2:]: float(r[c]) for c in contrib_cols if pd.notna(r.get(c))}
    return summary_sentence(r, contribs, level, MIN_EFFECT)


def project(bundle, rows, n_perm):
    parts = []
    for pos, grp in rows.groupby("position"):
        m, feats, neutral = bundle["models"][pos], bundle["features"][pos], bundle["neutral"][pos]
        base, actual, contrib = shapley_groups(m["mean"], grp, feats, neutral, n_perm=n_perm)
        out = grp.copy()
        out["proj"] = actual
        out["typical"] = base
        q10, q90 = m["q10"].predict(grp[feats]), m["q90"].predict(grp[feats])
        out["floor"] = np.minimum(q10, actual)
        out["ceiling"] = np.maximum(q90, actual)
        # median (50th percentile) when the model has one; otherwise the projection
        med = m["q50"].predict(grp[feats]) if "q50" in m else actual
        out["median"] = np.clip(med, out["floor"], out["ceiling"])
        for gname in contrib.columns:
            out["c_" + gname] = contrib[gname]
        parts.append(out)
    out = pd.concat(parts).sort_index()
    out["play_prob"] = 1 - out["own_miss_prob"].clip(0, 1)
    out.loc[out["own_miss_prob"] >= 0.99, "play_prob"] = 0.0          # ruled out
    out["proj_adj"] = out["proj"] * out["play_prob"]
    return out


def print_player(rank, r, bundle, contrib_cols):
    neutral = bundle["neutral"][r["position"]].to_dict()
    wk = f"{int(r['season'])} wk {int(r['week'])}"
    print(f"\n{rank:>2}. {r['name']}  ({r['position']}, {r['team']}) vs {r['opponent_team']}  -  {wk}")
    line = f"    Projection {r['proj']:.1f} pts   floor {r['floor']:.1f}  |  ceiling {r['ceiling']:.1f}"
    if not r["is_future"]:
        line += f"   (actual: {r['fp']:.1f})"
    print(line)
    if r["own_status"]:
        if r["play_prob"] == 0:
            print(f"    STATUS: {r['own_status']} - ruled out; projection below assumes he plays")
        else:
            print(f"    STATUS: {r['own_status']} - projection assumes he plays "
                  f"(availability-adjusted {r['proj_adj']:.1f})")
    print("    " + summary_line(r, contrib_cols))
    contrib = pd.Series({c[2:]: r[c] for c in contrib_cols})
    order = contrib.abs().sort_values(ascending=False)
    shown = [g for g in order.index[:SHOW_TOP] if abs(contrib[g]) >= MIN_EFFECT] or list(order.index[:3])
    for gname in shown:
        print(f"      {contrib[gname]:+5.1f}  {gname:<20} {describe(gname, r, neutral)}")
    rest = contrib.drop(shown)
    if len(rest):
        print(f"      {rest.sum():+5.1f}  {'Other factors':<20} {len(rest)} smaller factors")


# ---------------------------------------------------------------------------
# Helpers for the web app. They take rows from predict_week.predict_week, which
# are explain.project() output with app-friendly column names
# (player_display_name, projected) plus risk and live injury columns.
# ---------------------------------------------------------------------------
def factor_contributions(row):
    """{factor group: points} for one projected row."""
    return {k[2:]: float(v) for k, v in row.items()
            if isinstance(k, str) and k.startswith("c_") and pd.notna(v)}


def _as_project_row(row):
    """Row with the column names summary_line/describe expect."""
    r = pd.Series(dict(row))
    r["proj"] = r.get("projected", r.get("proj"))
    return r


def player_reasons(row, level=DETAILED):
    """Everything the app's "Why this projection" panel shows, at one level:
    {"summary": str, "factors": [(group, contribution, sentence), ...] largest effect first,
     "range": str, "injury": str or ""}."""
    r = _as_project_row(row)
    contrib = factor_contributions(r)
    neutral = {"opp_allowed_avg": r.get("neutral_opp_allowed", np.nan)}
    order = sorted(contrib, key=lambda g: abs(contrib[g]), reverse=True)
    factors = [(g, contrib[g], factor_sentence(g, r, level, contrib[g], neutral)) for g in order]
    injury = ""
    status = r.get("injury_status")
    if isinstance(status, str) and status.startswith("Questionable"):
        play = r.get("play_prob")
        chance = f" (about {play:.0%} likely to play)" if pd.notna(play) and play < 1 else ""
        injury = (f"Listed as questionable{chance}: they might not play. Check the final injury "
                  "report before the game." if level == SIMPLE else
                  f"Questionable{chance}; confirm inactives ~90 minutes before kickoff.")
    return {"summary": summary_sentence(r, contrib, level, MIN_EFFECT),
            "factors": factors, "range": range_sentence(r, level), "injury": injury}


def headline(row):
    """Short summary of the biggest factors, e.g. 'Matchup +1.4, Game script -0.9'."""
    contrib = factor_contributions(row)
    top = [g for g in sorted(contrib, key=lambda g: abs(contrib[g]), reverse=True)[:2]
           if abs(contrib[g]) >= MIN_EFFECT]
    if not top:
        return "Close to typical"
    return ", ".join(f"{g} {contrib[g]:+.1f}" for g in top)


def compare(start, sit, score="projected"):
    """Why `start` is recommended over `sit` (markdown string)."""
    label = {"projected": "projected", "floor": "floor", "ceiling": "ceiling"}.get(score, score)
    text = (f"**{start['player_display_name']}** over **{sit['player_display_name']}**: "
            f"{start[score] - sit[score]:+.1f} pts {label}")
    if score != "projected":
        text += f" ({start['projected']:.1f} vs {sit['projected']:.1f} projected)"

    a, b = factor_contributions(start), factor_contributions(sit)
    diffs = {g: a.get(g, 0) - b.get(g, 0) for g in set(a) | set(b)}
    edges = [f"{g.lower()} ({d:+.1f})" for g, d in
             sorted(diffs.items(), key=lambda kv: kv[1], reverse=True)[:2] if d >= 0.5]
    if start["floor"] - sit["floor"] >= 1:
        edges.append(f"higher floor ({start['floor']:.1f} vs {sit['floor']:.1f})")
    if start["ceiling"] - sit["ceiling"] >= 1:
        edges.append(f"higher ceiling ({start['ceiling']:.1f} vs {sit['ceiling']:.1f})")
    if edges:
        text += ". Edge: " + ", ".join(edges)
    return text + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--team")
    ap.add_argument("--player")
    ap.add_argument("--pos")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--perms", type=int, default=24, help="more = smoother factor values, slower")
    ap.add_argument("--include-all", action="store_true", help="also show low-usage players")
    ap.add_argument("--csv", help="where to save every projection (default outputs/projections_<season>_w<week>.csv)")
    a = ap.parse_args()

    bundle = joblib.load("models/model.joblib")
    if bundle["scoring"] != scoring.SCORING_NAME:
        print(f"[warn] model was trained with '{bundle['scoring']}' scoring but scoring.py says "
              f"'{scoring.SCORING_NAME}'. Re-run train_model.py.")
    panel = build_features(include_future=True, verbose=False)

    if a.season and a.week:
        rows = panel[(panel["season"] == a.season) & (panel["week"] == a.week)]
        print(f"Looking back at {a.season} week {a.week} (the saved model was trained on this week, "
              f"so the fit looks better than it would live).")
    else:
        fut = panel[panel["is_future"] & ~panel["is_bye"]]   # bye rows are never projected
        if fut.empty:
            raise SystemExit("No upcoming games found in data/schedules.csv. Use --season and --week.")
        n_def = fut[fut["position"] == "DST"].groupby(["season", "week"]).size()
        ok = n_def[n_def >= 12]
        season, week = (ok if len(ok) else n_def).index.min()
        rows = fut[(fut["season"] == season) & (fut["week"] == week)]
    if rows.empty:
        raise SystemExit("No rows for that week.")

    season, week = int(rows["season"].iloc[0]), int(rows["week"].iloc[0])
    if a.team:
        rows = rows[rows["team"] == a.team.upper()]
    if a.pos:
        rows = rows[rows["position"] == a.pos.upper()]
    if a.player:
        rows = rows[rows["name"].str.contains(a.player, case=False, na=False)]
    elif not a.include_all:
        rows = rows[eval_mask(rows)]
    if rows.empty:
        if a.player:
            byes = panel[panel["is_bye"] & (panel["season"] == season) & (panel["week"] == week)
                         & panel["name"].str.contains(a.player, case=False, na=False)]
            if not byes.empty:
                raise SystemExit(", ".join(sorted(byes["name"] + " (" + byes["team"] + ")"))
                                 + f" on bye in {season} week {week}.")
        raise SystemExit("No players matched.")

    if rows["is_future"].any():
        inj = pd.read_csv("data/injuries.csv", usecols=["season", "week"], low_memory=False)
        if not ((inj["season"] == season) & (inj["week"] == week)).any():
            print(f"[note] No injury report for {season} week {week} has been published yet, so every player "
                  f"below counts as healthy. Re-run load_data.py after the Wednesday/Thursday reports.")

    out = project(bundle, rows, a.perms)
    contrib_cols = [c for c in out.columns if c.startswith("c_")]
    out["summary"] = out.apply(lambda r: summary_line(r, contrib_cols), axis=1)
    out = out.sort_values("proj_adj", ascending=False)

    path = Path(a.csv or f"outputs/projections_{season}_w{week}.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = (["season", "week", "name", "position", "team", "opponent_team", "proj", "floor", "ceiling",
             "play_prob", "proj_adj", "typical", "own_status", "summary", "fp"] + contrib_cols)
    out[keep].round(2).to_csv(path, index=False)

    n = len(out) if (a.player or a.team) else a.top
    print(f"\n=== {season} week {week}: {len(out)} players, showing {min(n, len(out))} "
          f"(sorted by availability-adjusted projection; scoring: {scoring.SCORING_NAME}) ===")
    for i, (_, r) in enumerate(out.head(n).iterrows(), 1):
        print_player(i, r, bundle, contrib_cols)
    print(f"\nSaved all {len(out)} projections with factor values to {path}")


if __name__ == "__main__":
    main()