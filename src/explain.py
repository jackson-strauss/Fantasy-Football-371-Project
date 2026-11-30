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
from modeling import eval_mask, shapley_groups

SHOW_TOP = 6          # factors shown with detail per player
MIN_EFFECT = 0.3      # smaller effects are lumped into "other factors"


def f(v, fmt, na="n/a"):
    return na if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def describe(group, r, neutral):
    """One line saying what the factor looks like for this player this week."""
    pos, opp, team = r["position"], r["opponent_team"], r["team"]
    g = lambda c: r.get(c, np.nan)
    if group == "Recent form":
        return (f"averaging {f(g('fp_roll3'), '.1f')} pts over the last 3 games "
                f"({f(g('fp_roll6'), '.1f')} over 6, {f(g('fp_career_avg'), '.1f')} since 2018)")
    if group == "Usage & role":
        if pos == "RB":
            return (f"{f(g('carry_share_roll3'), '.0%')} of team carries, {f(g('rz_carries_roll3'), '.1f')} red-zone "
                    f"carries/g, {f(g('target_share_roll3'), '.0%')} target share, {f(g('snap_pct_roll3'), '.0%')} of snaps")
        if pos in ("WR", "TE"):
            return (f"{f(g('target_share_roll3'), '.0%')} target share, {f(g('rz_targets_roll3'), '.1f')} red-zone "
                    f"targets/g, {f(g('snap_pct_roll3'), '.0%')} of snaps")
        if pos == "QB":
            return (f"{f(g('attempts_roll3'), '.0f')} pass attempts/g and {f(g('carries_roll3'), '.1f')} carries/g "
                    f"recently, {f(g('snap_pct_roll3'), '.0%')} of snaps")
        return "role is steady (no usage data for this position)"
    if group == "Opportunity quality":
        return (f"recent touches/targets were worth {f(g('exp_fp_roll3'), '.1f')} expected pts per game; actual minus "
                f"expected over the last 6 games is {f(g('fp_over_exp_roll6'), '+.1f')} (positive = running hot)")
    if group == "Matchup":
        who = {"DST": "DSTs", "K": "kickers"}.get(pos, f"{pos}s")
        return (f"{opp} has given up {f(g('opp_allowed_avg'), '.1f')} pts/g to {who} lately (typical "
                f"{f(neutral.get('opp_allowed_avg', np.nan), '.1f')}); its defense allows {f(g('opp_def_pass_epa'), '+.2f')} "
                f"EPA/pass and {f(g('opp_def_rush_epa'), '+.2f')} EPA/rush, sacks on {f(g('opp_def_sack_rate'), '.1%')} of dropbacks")
    if group == "Game script":
        sp = g("spread_team")
        side = "pick'em" if (np.isnan(sp) or sp == 0) else (f"favored by {sp:.1f}" if sp > 0 else f"underdog by {-sp:.1f}")
        return (f"{team} {side}, implied to score {f(g('team_implied'), '.1f')} "
                f"(game total {f(g('total_line'), '.1f')}); {opp} implied {f(g('opp_implied'), '.1f')}")
    if group == "Team offense":
        return (f"{team} runs {f(g('team_plays'), '.0f')} plays/g, {f(g('team_pass_rate'), '.0%')} passing; "
                f"{f(g('team_off_pass_epa'), '+.2f')} EPA/pass, {f(g('team_off_rush_epa'), '+.2f')} EPA/rush")
    if group == "Teammate injuries":
        desc = g("tm_inj_desc") or ""
        if not desc:
            return "no notable teammates on the injury report"
        return (f"hurt teammates: {desc}; they normally take {f(g('tm_vac_targets'), '.0%')} of the team's targets "
                f"and {f(g('tm_vac_carries'), '.0%')} of its carries")
    if group == "Own injury status":
        return (g("own_status") or "healthy (not on the injury report)") + \
               (f"; missed {g('own_out_weeks4'):.0f} of the last 4 weeks" if g("own_out_weeks4") >= 1 else "")
    if group == "QB situation":
        s = f"{team}'s starting QB is averaging {f(g('team_qb_form'), '.1f')} pts over his last 6"
        return s + (" (new starter this week)" if g("qb_change") == 1 else "")
    if group == "Schedule & rest":
        tags = [t for t, c in [("short week", "is_short_week"), ("off a bye", "is_post_bye"),
                               ("divisional game", "is_div"), ("primetime", "is_primetime")] if g(c) == 1]
        return f"{f(g('rest_days'), '.0f')} days of rest" + (" (" + ", ".join(tags) + ")" if tags else "")
    if group == "Weather & venue":
        wx = ""
        if not np.isnan(g("temp")):
            wx = f", {g('temp'):.0f}F, wind {f(g('wind'), '.0f')} mph"
        return ("home" if g("is_home") == 1 else "away") + (", dome" if g("is_dome") == 1 else ", outdoors") + wx
    if group == "Age & workload":
        return (f"{f(g('touches_17'), '.0f')} touches (carries + catches) over the last 17 games; "
                f"age {f(g('age'), '.1f')}, {f(g('years_exp'), '.0f')} years in the league")
    return ""


def summary_line(r, contrib_cols):
    pos = r["position"]
    c = r[contrib_cols].astype(float)
    c.index = [i[2:] for i in c.index]
    ups = c[c >= MIN_EFFECT].sort_values(ascending=False).head(3)
    downs = c[c <= -MIN_EFFECT].sort_values().head(2)
    s = f"Projected {r['proj']:.1f} pts vs {r['typical']:.1f} for a typical {pos} in an average spot"
    if ups.empty and downs.empty:
        return s + ": close to typical in every respect."
    bits = []
    if not ups.empty:
        bits.append("lifted by " + ", ".join(f"{k.lower()} ({v:+.1f})" for k, v in ups.items()))
    if not downs.empty:
        bits.append("held back by " + ", ".join(f"{k.lower()} ({v:+.1f})" for k, v in downs.items()))
    return s + ": " + "; ".join(bits) + "."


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
        fut = panel[panel["is_future"]]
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