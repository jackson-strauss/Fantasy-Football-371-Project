"""League scoring settings.

Change SCORING_NAME ("ppr", "half" or "std") or edit the dictionaries below to
match your league. Everything (the target the model learns, the features that
are built from past games) is computed with these rules, so after changing
them re-run train_model.py.
"""
import os

import numpy as np
import pandas as pd

SCORING_NAME = os.environ.get("FF_SCORING", "ppr")

_BASE = dict(
    pass_yd=0.04, pass_td=4.0, pass_int=-2.0,
    rush_yd=0.1, rush_td=6.0,
    rec_yd=0.1, rec_td=6.0,
    fumble_lost=-2.0, two_pt=2.0,
    te_rec_bonus=0.0,          # extra points per reception for TEs ("TE premium")
)
OFFENSE_RULES = {
    "ppr": {**_BASE, "rec": 1.0},
    "half": {**_BASE, "rec": 0.5},
    "std": {**_BASE, "rec": 0.0},
}
K_RULES = dict(fg_0_39=3.0, fg_40_49=4.0, fg_50_plus=5.0, pat=1.0, fg_miss=-1.0)
DST_RULES = dict(
    sack=1.0, interception=2.0, fumble_rec=2.0, safety=2.0, td=6.0,
    # (points allowed <= threshold, fantasy points); anything above the last tier gets pa_default
    pa_tiers=[(0, 10.0), (6, 7.0), (13, 4.0), (20, 1.0), (27, 0.0), (34, -1.0)],
    pa_default=-4.0,
)


def get_rules(name=None):
    name = name or SCORING_NAME
    return {"name": name, "off": OFFENSE_RULES[name], "k": K_RULES, "dst": DST_RULES}


def num(df, name):
    """A column as numbers (NaN -> 0), or zeros with a warning if it is missing."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(0)
    print(f"  [warn] column '{name}' not found, treating as 0")
    return pd.Series(0.0, index=df.index)


def offense_points(df, r):
    """Fantasy points for QB/RB/WR/TE from raw weekly stats."""
    fum = num(df, "rushing_fumbles_lost") + num(df, "receiving_fumbles_lost") + num(df, "sack_fumbles_lost")
    twopt = num(df, "passing_2pt_conversions") + num(df, "rushing_2pt_conversions") + num(df, "receiving_2pt_conversions")
    pts = (r["pass_yd"] * num(df, "passing_yards") + r["pass_td"] * num(df, "passing_tds")
           + r["pass_int"] * num(df, "passing_interceptions")
           + r["rush_yd"] * num(df, "rushing_yards") + r["rush_td"] * (num(df, "rushing_tds") + num(df, "special_teams_tds"))
           + r["rec_yd"] * num(df, "receiving_yards") + r["rec_td"] * num(df, "receiving_tds")
           + r["rec"] * num(df, "receptions")
           + r["fumble_lost"] * fum + r["two_pt"] * twopt)
    if r.get("te_rec_bonus"):
        pts = pts + r["te_rec_bonus"] * num(df, "receptions") * (df["position"] == "TE")
    return pts


def kicker_points(df, k):
    short = num(df, "fg_made_0_19") + num(df, "fg_made_20_29") + num(df, "fg_made_30_39")
    return (k["fg_0_39"] * short + k["fg_40_49"] * num(df, "fg_made_40_49")
            + k["fg_50_plus"] * (num(df, "fg_made_50_59") + num(df, "fg_made_60_"))
            + k["pat"] * num(df, "pat_made") + k["fg_miss"] * num(df, "fg_missed"))


def dst_points(df, d):
    """Team defense points. `df` needs pts_against plus the team's defensive stats."""
    pa = df["pts_against"].to_numpy(dtype=float)
    conds = [pa <= t for t, _ in d["pa_tiers"]]
    pa_pts = np.select(conds, [v for _, v in d["pa_tiers"]], default=d["pa_default"])
    return (d["sack"] * num(df, "def_sacks") + d["interception"] * num(df, "def_interceptions")
            + d["fumble_rec"] * num(df, "fumble_recovery_opp") + d["safety"] * num(df, "def_safeties")
            + d["td"] * (num(df, "def_tds") + num(df, "special_teams_tds")) + pa_pts)