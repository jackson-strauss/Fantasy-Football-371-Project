"""Shrinks the huge nflverse play-by-play table to just the columns we need."""
import numpy as np
import pandas as pd

PBP_COLS = [
    "season", "week", "season_type", "posteam", "defteam", "play_type", "sack", "qb_hit",
    "yardline_100", "air_yards", "yards_gained", "epa", "complete_pass", "pass_touchdown",
    "rush_touchdown", "rusher_player_id", "receiver_player_id", "two_point_attempt",
]


def slim_pbp(df):
    """Regular-season run and pass plays only, with short column names."""
    df = df[df["season_type"] == "REG"]
    df = df[df["play_type"].isin(["pass", "run"])]
    if "two_point_attempt" in df.columns:
        df = df[df["two_point_attempt"].fillna(0) == 0]

    def col(name, default=0):
        return pd.to_numeric(df[name], errors="coerce") if name in df.columns else default

    out = pd.DataFrame({
        "season": df["season"].to_numpy(),
        "week": df["week"].to_numpy(),
        "posteam": df["posteam"].to_numpy(),
        "defteam": df["defteam"].to_numpy(),
        "is_pass": (df["play_type"] == "pass").to_numpy(),
        "is_sack": (col("sack").fillna(0) == 1).to_numpy(),
        "qb_hit": col("qb_hit").fillna(0).to_numpy(),
        "yardline_100": col("yardline_100").to_numpy(),
        "air_yards": col("air_yards").to_numpy(),
        "yards_gained": col("yards_gained").to_numpy(),
        "epa": col("epa").to_numpy(),
        "complete": col("complete_pass").fillna(0).to_numpy(),
        "td": (col("pass_touchdown").fillna(0) + col("rush_touchdown").fillna(0)).to_numpy(),
        "rusher_id": df["rusher_player_id"].to_numpy() if "rusher_player_id" in df.columns else np.nan,
        "receiver_id": df["receiver_player_id"].to_numpy() if "receiver_player_id" in df.columns else np.nan,
    })
    return out.reset_index(drop=True)