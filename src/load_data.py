"""Download every nflverse table the project uses into data/*.csv.

Re-run this each week during the season to refresh everything.
"""
import time
from pathlib import Path

import pandas as pd
import nflreadpy as nfl

from pbp_utils import PBP_COLS, slim_pbp

Path("data").mkdir(exist_ok=True)

current = nfl.get_current_season()
seasons = list(range(2018, current + 1))
print(f"Seasons: {seasons[0]}-{seasons[-1]}")


def with_retries(fn, what, attempts=4):
    """nflverse downloads occasionally arrive truncated; just try again."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - any download/parse error is worth a retry
            if i == attempts:
                raise
            print(f"  {what} failed ({type(e).__name__}), retrying ({i}/{attempts - 1})...")
            time.sleep(3 * i)


def save(name, loader):
    print(f"Downloading {name}...")
    df = with_retries(lambda: loader(seasons).to_pandas(), name)
    df.to_csv(f"data/{name}.csv", index=False)
    print(f"  saved data/{name}.csv  shape={df.shape}")
    return df


tables = {
    "weekly": save("weekly", nfl.load_player_stats),        # includes kickers
    "schedules": save("schedules", nfl.load_schedules),     # Vegas lines, rest, weather, starting QBs
    "injuries": save("injuries", nfl.load_injuries),        # report status + practice participation
    "team_stats": save("team_stats", nfl.load_team_stats),
    "snap_counts": save("snap_counts", nfl.load_snap_counts),
    "rosters": save("rosters", nfl.load_rosters),           # ages, experience, ID map
}

# Play-by-play is big, so shrink each season before keeping it
print("Downloading play-by-play (one season at a time)...")
slim = []
for s in seasons:
    pbp = with_retries(lambda: nfl.load_pbp([s]), f"play-by-play {s}")
    cols = [c for c in PBP_COLS if c in pbp.columns]
    slim.append(slim_pbp(pbp.select(cols).to_pandas()))
    print(f"  {s}: {len(slim[-1])} plays")
pd.concat(slim, ignore_index=True).to_csv("data/pbp_slim.csv", index=False)
print("  saved data/pbp_slim.csv")

# Sanity check: columns the feature code expects
expected = {
    "weekly": ["player_id", "player_display_name", "position", "season", "week", "season_type",
               "team", "opponent_team", "targets", "carries", "receptions", "attempts",
               "target_share", "air_yards_share", "wopr", "passing_yards", "rushing_yards",
               "receiving_yards", "fg_made_0_19", "fg_missed", "pat_made"],
    "schedules": ["season", "week", "game_type", "home_team", "away_team", "home_score",
                  "away_score", "spread_line", "total_line", "roof", "temp", "wind",
                  "away_rest", "home_rest", "div_game", "weekday", "gametime",
                  "home_qb_id", "away_qb_id"],
    "injuries": ["season", "week", "team", "gsis_id", "position", "full_name",
                 "report_status", "practice_status"],
    "team_stats": ["season", "week", "team", "def_sacks", "def_interceptions", "def_tds",
                   "def_safeties", "fumble_recovery_opp", "special_teams_tds"],
    "snap_counts": ["season", "week", "pfr_player_id", "offense_pct"],
    "rosters": ["season", "gsis_id", "pfr_id", "birth_date", "years_exp"],
}
print()
for name, cols in expected.items():
    missing = [c for c in cols if c not in tables[name].columns]
    print(f"{name}: " + ("all expected columns present" if not missing else f"[MISSING] {missing}"))