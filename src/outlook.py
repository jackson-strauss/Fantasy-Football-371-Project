"""Multi-week projections ("outlook") and the horizon backtest that measures them.

How week t+k is projected from what is known before week t (the "anchor" week):

* Player history (recent form, usage, opportunity quality, workload, team offense,
  the team's QB form) is frozen at its value as of the anchor week. Re-running the
  rolling features on future placeholder rows would instead average over fewer and
  fewer real games as k grows.
* The target week supplies only what is known in advance: the opponent, home/away,
  rest days, divisional and primetime flags, dome.
* The opponent's defensive numbers (points allowed to the position, EPA allowed,
  pressure) are also frozen as of the anchor week.
* Vegas lines are published about a week ahead and injury reports a few days
  ahead, so at horizons 2+ the lines are left blank and injury inputs are zero.

train_model.py runs this same code on past weeks (horizon_backtest), so the
accuracy shown next to the outlook is the accuracy of exactly this procedure.
"""
import numpy as np
import pandas as pd

from modeling import eval_mask

HORIZONS = (1, 2, 3, 4)
LAST_REG_WEEK = 18

# Not known more than a week ahead
HORIZON_NAN = ["spread_team", "total_line", "team_implied", "opp_implied", "temp", "wind"]
HORIZON_ZERO = ["own_miss_prob", "own_practice_level", "tm_loss_same_higher", "tm_loss_other",
                "tm_n_out", "tm_vac_targets", "tm_vac_carries", "qb_change"]
# Known from the schedule for every week
SCHEDULE_COLS = ["is_home", "rest_days", "opp_rest", "is_short_week", "is_post_bye", "is_div",
                 "is_primetime", "is_dome"]
# Team-level rolling stats (frozen at the anchor)
TEAM_COLS = ["team_off_form", "team_def_form", "team_plays", "team_pass_rate",
             "team_off_pass_epa", "team_off_rush_epa"]
# Opponent columns <- that team's own column in the team-game table
OPP_COLS = {"opp_off_form": "team_off_form", "opp_def_form": "team_def_form",
            "opp_def_pass_epa": "def_pass_epa", "opp_def_rush_epa": "def_rush_epa",
            "opp_def_sack_rate": "def_sack_rate", "opp_def_qb_hit_rate": "def_qb_hit_rate"}

MATCHUP_LABELS = ("Easy", "Neutral", "Tough")


# ---------------------------------------------------------------------------
# Snapshots "as of" the anchor week
# ---------------------------------------------------------------------------
def team_snapshot(team_games, season, week):
    """Each team's rolling stats as of `week`: its first game on or after `week`
    (rolling columns there only use earlier games, so nothing from week+ leaks in)."""
    tg = team_games[(team_games["season"] == season) & (team_games["week"] >= week)]
    return tg.sort_values("week").groupby("team").head(1).set_index("team")


def opp_allowed_snapshot(opp_allowed, season, week):
    """Points each defense allowed to each position as of `week`, indexed by
    (opponent_team, position). Uses the defense's first game on or after `week`;
    if it has none left, its last earlier game (one game stale, never future)."""
    oa = opp_allowed.dropna(subset=["opponent_team"])
    t = oa["season"] * 100 + oa["week"]
    anchor = season * 100 + week
    after = (oa[(oa["season"] == season) & (t >= anchor)].sort_values("week")
             .groupby(["opponent_team", "position"]).head(1))
    before = (oa[t < anchor].sort_values(["season", "week"])
              .groupby(["opponent_team", "position"]).tail(1))
    snap = pd.concat([after, before]).drop_duplicates(["opponent_team", "position"], keep="first")
    return snap.set_index(["opponent_team", "position"])["opp_allowed_avg"]


def horizon_rows(snapshot, tables, anchor, target_week):
    """Feature rows for `target_week`, built from players' rows at the anchor week.

    snapshot: panel rows at the anchor week (one per player; future placeholder rows,
    including bye-week rows, or played rows in a backtest).
    Returns the same players with season/week = target and is_bye set.
    """
    season, week = anchor
    if target_week == week:
        rows = snapshot.copy()
        rows["is_bye"] = rows["opponent_team"].isna()
        return rows

    tg = tables["team_games"]
    target = tg[(tg["season"] == season) & (tg["week"] == target_week)]
    target = target[["team", "opp"] + SCHEDULE_COLS].drop_duplicates("team")
    rows = (snapshot.drop(columns=["opponent_team"] + SCHEDULE_COLS, errors="ignore")
            .merge(target, on="team", how="left")
            .rename(columns={"opp": "opponent_team"}))
    rows.index = snapshot.index
    rows["season"], rows["week"] = season, target_week
    rows["is_bye"] = rows["opponent_team"].isna()

    snap = team_snapshot(tg, season, week)
    for c in TEAM_COLS:
        rows[c] = rows["team"].map(snap[c]) if c in snap else np.nan
    for new, src in OPP_COLS.items():
        rows[new] = rows["opponent_team"].map(snap[src]) if src in snap else np.nan
    oa = opp_allowed_snapshot(tables["opp_allowed"], season, week)
    rows["opp_allowed_avg"] = [oa.get((o, p), np.nan)
                               for o, p in zip(rows["opponent_team"], rows["position"])]
    # The team's QB form: keep the player's own snapshot value; bye-week snapshot rows
    # don't have one, so borrow a teammate's from the same anchor week
    if "team_qb_form" in rows:
        team_qb = snapshot.groupby("team")["team_qb_form"].max()
        rows["team_qb_form"] = rows["team_qb_form"].fillna(rows["team"].map(team_qb))

    for c in HORIZON_NAN:
        rows[c] = np.nan
    for c in HORIZON_ZERO:
        rows[c] = 0.0
    return rows


# ---------------------------------------------------------------------------
# Predictions (fast: no factor attribution)
# ---------------------------------------------------------------------------
def predict_rows(bundle, rows):
    """Projection, floor (10th pct), median and ceiling (90th pct) for each row."""
    out = rows.copy()
    for c in ["projected", "floor", "median", "ceiling"]:
        out[c] = np.nan
    for pos, grp in rows.groupby("position"):
        m, feats = bundle["models"][pos], bundle["features"][pos]
        X = grp[feats]
        proj = m["mean"].predict(X)
        floor = np.minimum(m["q10"].predict(X), proj)
        ceiling = np.maximum(m["q90"].predict(X), proj)
        median = m["q50"].predict(X) if "q50" in m else proj
        out.loc[grp.index, "projected"] = proj
        out.loc[grp.index, "floor"] = floor
        out.loc[grp.index, "ceiling"] = ceiling
        out.loc[grp.index, "median"] = np.clip(median, floor, ceiling)
    return out


def widen(df, scales):
    """Widen floor/ceiling around the projection by the measured per-horizon factor."""
    s = df["horizon"].map(lambda h: scales.get(int(h), scales.get(str(int(h)), 1.0)))
    out = df.copy()
    out["floor_model"], out["ceiling_model"] = df["floor"], df["ceiling"]
    out["floor"] = df["projected"] - s * (df["projected"] - df["floor"])
    out["ceiling"] = df["projected"] + s * (df["ceiling"] - df["projected"])
    out["median"] = out["median"].clip(out["floor"], out["ceiling"])
    return out


# ---------------------------------------------------------------------------
# Schedule strength
# ---------------------------------------------------------------------------
def matchup_table(opp_allowed, season, week):
    """For every (defense, position): points allowed as of `week`, its rank (1 = most
    allowed, i.e. easiest) and an Easy / Neutral / Tough label by thirds."""
    snap = opp_allowed_snapshot(opp_allowed, season, week).rename("allowed").reset_index()
    snap["rank"] = snap.groupby("position")["allowed"].rank(ascending=False, method="min")
    snap["n"] = snap.groupby("position")["allowed"].transform("count")
    # ease: 1 = the defense that allows the most, 0 = the one that allows the least
    snap["ease"] = 1 - (snap["rank"] - 1) / (snap["n"] - 1).clip(lower=1)
    snap["matchup"] = ease_label(snap["ease"])
    return snap.set_index(["opponent_team", "position"])


def ease_label(ease):
    return pd.Series(np.select([ease >= 2 / 3, ease <= 1 / 3], ["Easy", "Tough"], "Neutral"),
                     index=getattr(ease, "index", None))


def schedule_summary(weekly):
    """Per player: average ease over the non-bye weeks in the span, labeled by thirds."""
    played = weekly[~weekly["is_bye"]]
    agg = played.groupby("player_id").agg(avg_ease=("ease", "mean"),
                                          avg_rank=("opp_rank", "mean"),
                                          games=("week", "count"))
    agg["schedule"] = ease_label(agg["avg_ease"])
    return agg


# ---------------------------------------------------------------------------
# Horizon backtest (used by train_model.py)
# ---------------------------------------------------------------------------
def horizon_backtest(bundle, panel, tables, anchors, horizons=HORIZONS):
    """Project horizons 1..4 from each anchor week and compare with what happened.

    bundle: {"models": {pos: {...}}, "features": {pos: [...]}} trained only on seasons
    before the anchors. panel: played rows (include_future=False). Players need a
    row at the anchor week (players on bye at the anchor are skipped) and a played
    game for the same team in the target week. Relevance (eval_mask) is decided
    from the anchor-week row, so every horizon is scored on the same players.
    """
    results = []
    for season, week in anchors:
        snap = panel[(panel["season"] == season) & (panel["week"] == week)]
        if snap.empty:
            continue
        relevant = set(snap.loc[eval_mask(snap), "id"])
        actual = panel.loc[panel["season"] == season, ["id", "week", "team", "fp"]]
        for h in horizons:
            target = week + h - 1
            if target > LAST_REG_WEEK:
                continue
            rows = horizon_rows(snap, tables, (season, week), target)
            rows = rows[~rows["is_bye"]]
            if rows.empty:
                continue
            pred = predict_rows(bundle, rows)
            got = pred[["id", "position", "team", "projected", "floor", "median", "ceiling",
                        "fp_roll3"]].merge(actual[actual["week"] == target],
                                           on=["id", "team"], how="inner")
            if got.empty:
                continue
            got["season"], got["anchor_week"], got["horizon"] = season, week, h
            got["relevant"] = got["id"].isin(relevant)
            results.append(got)
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def coverage(bt, scale=1.0):
    lo = bt["projected"] - scale * (bt["projected"] - bt["floor"])
    hi = bt["projected"] + scale * (bt["ceiling"] - bt["projected"])
    return float(((bt["fp"] >= lo) & (bt["fp"] <= hi)).mean())


def fit_scales(bt, horizons=HORIZONS):
    """Per-horizon widening factor: the smallest s >= 1 for which horizon h's
    floor-to-ceiling range covers real scores as often as horizon 1's does.
    Fit on a validation season, then checked on the test seasons."""
    bt = bt[bt["relevant"]]
    target = coverage(bt[bt["horizon"] == 1])
    scales = {1: 1.0}
    for h in horizons:
        if h == 1:
            continue
        sub = bt[bt["horizon"] == h]
        s = 1.0
        while sub.size and coverage(sub, s) < target and s < 3.0:
            s = round(s + 0.01, 2)
        scales[h] = s
    return scales, target


def summarize(bt, scales):
    """One row per horizon: players scored, average error (model and 3-game-average
    baseline), and how often the score landed inside the range before / after widening."""
    bt = bt[bt["relevant"]]
    rows = []
    for h, g in bt.groupby("horizon"):
        rows.append({
            "horizon": int(h), "n": int(len(g)), "anchors": int(g[["season", "anchor_week"]]
                                                               .drop_duplicates().shape[0]),
            "mae": float((g["fp"] - g["projected"]).abs().mean()),
            "baseline_mae": float((g["fp"] - g["fp_roll3"]).abs().mean()),
            "coverage_model": coverage(g),
            "scale": float(scales.get(int(h), 1.0)),
            "coverage_shown": coverage(g, scales.get(int(h), 1.0)),
        })
    return rows
