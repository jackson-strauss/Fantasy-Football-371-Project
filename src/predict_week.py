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
    fut = panel[panel["is_future"]]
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

    rows = panel[(panel["season"] == season) & (panel["week"] == week)]
    if rows.empty:
        raise SystemExit(f"No data for {season} week {week}. Only played weeks and the next "
                         "unplayed week can be projected.")

    out = project(bundle, rows, n_perm)
    out = out.rename(columns={"name": "player_display_name", "id": "player_id",
                              "proj": "projected"})
    out["median"] = out["projected"]            # center of the simulated outcome distribution
    out["actual"] = out["fp"].where(~out["is_future"])
    out["neutral_opp_allowed"] = out["position"].map(
        {p: bundle["neutral"][p].get("opp_allowed_avg", np.nan) for p in bundle["neutral"]})
    out = add_risk_labels(out)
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
