"""Project fantasy points for every player and defense in a week.

Usage (from the project root):
    python src/predict_week.py                       # next unplayed week
    python src/predict_week.py --season 2026 --week 10
    python src/predict_week.py --position WR --top 30

Uses the per-position models from train_model.py and the feature table from
features.build_features. Played weeks can be looked back at (actual points are
shown); only the next unplayed week can be projected, because the features need
that week's schedule, Vegas lines and injury reports.

This module is the bridge to the rest of the app: it returns one row per player
with projected / floor / ceiling / risk, the factor contributions from
explain.project (c_<factor> columns), and live injury status.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from explain import project
from features import POSITIONS, build_features
from injuries import add_availability
from outlook import LAST_REG_WEEK, horizon_rows, matchup_table, predict_rows, widen

# Roughly how many players per position are startable in a 12-team league;
# risk labels are calibrated against this group
RELEVANT_PER_POSITION = {"QB": 24, "RB": 48, "WR": 60, "TE": 24, "K": 12, "DST": 12}


def load_bundle(model_path="models/model.joblib"):
    bundle = joblib.load(model_path)
    if "models" not in bundle:
        raise SystemExit(f"{model_path} is out of date. Re-run: python src/train_model.py")
    return bundle


def projectable_weeks(panel):
    """(season, week) pairs that can be shown: every played week plus the next unplayed one."""
    # A week can have both played and unplayed games (e.g. before Monday night)
    weeks = panel[["season", "week"]].drop_duplicates().astype(int)
    return sorted(map(tuple, weeks.to_numpy()))


def default_week(panel):
    """The next unplayed week with most of its games still to play."""
    fut = panel[panel["is_future"] & ~panel["is_bye"]]
    if fut.empty:
        last = panel.sort_values(["season", "week"]).iloc[-1]
        return int(last["season"]), int(last["week"])
    n_def = fut[fut["position"] == "DST"].groupby(["season", "week"]).size()
    ok = n_def[n_def >= 12]
    season, week = (ok if len(ok) else n_def).index.min()
    return int(season), int(week)


def add_risk_labels(out):
    """Steady / Moderate / Boom-bust: is this player's floor-to-ceiling range wider or
    narrower than is typical for a similar projection at the same position?
    "Typical" is a line fit through the fantasy-relevant players this week."""
    spread = out["ceiling"] - out["floor"]
    out["risk"] = "Moderate"
    for pos, idx in out.groupby("position").groups.items():
        relevant = out.loc[idx, "projected"].nlargest(RELEVANT_PER_POSITION.get(pos, 30)).index
        if len(relevant) < 6:
            continue
        slope, intercept = np.polyfit(out.loc[relevant, "projected"], spread.loc[relevant], 1)
        excess = spread.loc[idx] - (slope * out.loc[idx, "projected"] + intercept)
        lo, hi = excess.loc[relevant].quantile([1 / 3, 2 / 3])
        out.loc[idx, "risk"] = np.select([excess <= lo, excess > hi],
                                         ["Steady", "Boom/bust"], "Moderate")
    return out


def predict_week(season=None, week=None, panel=None, model_path="models/model.joblib",
                 n_perm=24, verbose=True):
    """Returns (projections DataFrame, season, week)."""
    bundle = load_bundle(model_path)
    if panel is None:
        panel = build_features(include_future=True, verbose=False)
    if season is None or week is None:
        season, week = default_week(panel)

    rows = panel[(panel["season"] == season) & (panel["week"] == week) & ~panel["is_bye"]]
    if rows.empty:
        raise SystemExit(f"No data for {season} week {week}. Only played weeks and the next "
                         "unplayed week can be projected.")

    out = project(bundle, rows, n_perm)          # includes the median (50th percentile)
    out = out.rename(columns={"name": "player_display_name", "id": "player_id",
                              "proj": "projected"})
    out["actual"] = out["fp"].where(~out["is_future"])
    out["neutral_opp_allowed"] = out["position"].map(
        {p: bundle["neutral"][p].get("opp_allowed_avg", np.nan) for p in bundle["neutral"]})
    out = add_risk_labels(out)

    # Opponent rank vs the position among the defenses playing this week (1 = most allowed)
    opp = out.drop_duplicates(["position", "opponent_team"])[
        ["position", "opponent_team", "opp_allowed_avg"]].dropna()
    opp["opp_rank"] = opp.groupby("position")["opp_allowed_avg"].rank(ascending=False, method="min")
    opp["opp_count"] = opp.groupby("position")["opponent_team"].transform("count")
    out = out.drop(columns=["opp_rank", "opp_count"], errors="ignore").merge(
        opp[["position", "opponent_team", "opp_rank", "opp_count"]],
        on=["position", "opponent_team"], how="left")
    for col in ["projected", "median", "floor", "ceiling", "typical", "proj_adj"]:
        out[col] = out[col].round(1)

    # Live availability (injury reports + IR / practice squad from weekly rosters).
    # Team defenses aren't affected.
    out = add_availability(out, season, week)
    out = out.sort_values("projected", ascending=False).reset_index(drop=True)

    trained_season = bundle["trained_through"][0]
    if verbose and season <= trained_season and not out["is_future"].any():
        print(f"Note: the model was trained on data through {bundle['trained_through']}, "
              f"so projections for this week are not a fair test.")
    return out, season, week


OUTLOOK_COLS = ["player_id", "player_display_name", "position", "team", "season", "week",
                "horizon", "opponent_team", "is_home", "is_bye", "projected", "median", "floor",
                "ceiling", "floor_model", "ceiling_model", "matchup", "ease", "opp_rank",
                "opp_count", "actual"]


def predict_weeks(season=None, start_week=None, n_weeks=4, panel=None, tables=None,
                  model_path="models/model.joblib", player_ids=None):
    """Per-player, per-week projections for weeks start_week .. start_week + n_weeks - 1.

    n_weeks=None covers every remaining regular-season week (for the trade analyzer).
    All target weeks are built from one feature table in a single pass: player history
    is frozen as of start_week and each week adds its schedule context (see
    outlook.horizon_rows). Ranges for later weeks are widened by the factors measured
    in train_model.py's horizon backtest; past the longest measured horizon the last
    measured factor is used. Bye weeks have is_bye=True and no projection.

    Returns (DataFrame with OUTLOOK_COLS, season, start_week).
    """
    bundle = load_bundle(model_path)
    if panel is None or tables is None:
        panel, tables = build_features(include_future=True, verbose=False, return_tables=True)
    if season is None or start_week is None:
        season, start_week = default_week(panel)

    snap = panel[(panel["season"] == season) & (panel["week"] == start_week)]
    if player_ids is not None:
        snap = snap[snap["id"].isin(set(player_ids))]
    if snap.empty:
        raise SystemExit(f"No players to project from {season} week {start_week}.")
    snap = snap.drop_duplicates("id", keep="last")

    tg = tables["team_games"]
    last_week = int(min(tg.loc[tg["season"] == season, "week"].max(), LAST_REG_WEEK))
    end = last_week if n_weeks is None else min(start_week + n_weeks - 1, last_week)

    pieces = []
    for target in range(start_week, end + 1):
        rows = horizon_rows(snap, tables, (season, start_week), target)
        rows["horizon"] = target - start_week + 1
        pieces.append(rows)
    rows = pd.concat(pieces, ignore_index=True)

    games = rows[~rows["is_bye"]]
    rows = rows.join(predict_rows(bundle, games)[["projected", "floor", "median", "ceiling"]])

    scales = {int(h): s for h, s in bundle.get("horizon_backtest", {}).get("scales", {}).items()}
    longest = max(scales) if scales else 1
    rows = widen(rows, {h: scales.get(min(h, longest), 1.0) for h in rows["horizon"].unique()})

    # Matchup difficulty from points each defense allowed to the position (as of start_week)
    mt = matchup_table(tables["opp_allowed"], season, start_week)
    idx = pd.MultiIndex.from_arrays([rows["opponent_team"], rows["position"]])
    looked = mt.reindex(idx)
    rows["matchup"] = looked["matchup"].to_numpy()
    rows["ease"] = looked["ease"].to_numpy()
    rows["opp_rank"] = looked["rank"].to_numpy()
    rows["opp_count"] = looked["n"].to_numpy()

    played = panel.loc[(panel["season"] == season) & ~panel["is_future"], ["id", "week", "fp"]]
    rows = rows.merge(played.rename(columns={"fp": "actual"}).drop_duplicates(["id", "week"]),
                      on=["id", "week"], how="left")
    out = rows.rename(columns={"id": "player_id", "name": "player_display_name"})
    out = out.reindex(columns=OUTLOOK_COLS)
    for c in ["projected", "median", "floor", "ceiling", "floor_model", "ceiling_model"]:
        out[c] = out[c].astype(float).round(1)
    return out.sort_values(["player_display_name", "week"]).reset_index(drop=True), season, start_week


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int)
    parser.add_argument("--position", choices=POSITIONS)
    parser.add_argument("--top", type=int, default=25, help="rows to print per position")
    parser.add_argument("--show-injured", action="store_true",
                        help="include players ruled out / on IR in the printed rankings")
    args = parser.parse_args()

    out, season, week = predict_week(args.season, args.week)

    Path("outputs").mkdir(exist_ok=True)
    out_path = f"outputs/predictions_{season}_wk{week}.csv"
    out.to_csv(out_path, index=False)

    cols = ["player_display_name", "team", "opponent_team", "projected", "floor", "ceiling",
            "risk", "injury_status"]
    if out["actual"].notna().any():
        cols.append("actual")

    shown = out if args.show_injured else out[out["available"]]
    positions = [args.position] if args.position else POSITIONS
    print(f"\nProjected fantasy points - {season} week {week}")
    for p in positions:
        print(f"\n== {p} ==")
        print(shown[shown["position"] == p][cols].head(args.top).to_string(index=False))

    hidden = (~out["available"]).sum()
    if hidden and not args.show_injured:
        print(f"\n{hidden} players ruled out / on IR hidden (use --show-injured to list them)")
    print(f"Saved all {len(out)} projections to {out_path}")


if __name__ == "__main__":
    main()
