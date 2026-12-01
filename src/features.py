"""Build the modelling table: one row per player (or team defense) per game.

Every rolling feature uses shift(1), so a row only sees games BEFORE it.
Vegas lines, injury reports, rest days and the listed starting QB are known
before kickoff, so they are legitimate inputs too.

build_features(include_future=True) also appends one placeholder row per
active player for the next unplayed week (fp = NaN), so the same code that
builds the training table builds the rows you want projections for.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import scoring
from display import TEAM_ALIASES
from scoring import num

DATA = Path("data")

# Old franchise abbreviations -> current ones, so every table joins cleanly
# (one shared mapping, defined in display.py)
TEAM_FIX = TEAM_ALIASES


def fix_teams(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(TEAM_FIX)
    return df

POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]
SKILL = ["QB", "RB", "WR", "TE"]

# Per-game columns that get a "last 3 games" rolling average
USAGE_RAW = ["targets", "carries", "target_share", "air_yards_share", "wopr", "carry_share",
             "attempts", "snap_pct", "rz_carries", "gl_carries", "rz_targets", "gl_targets",
             "exp_fp"]

# ---------------------------------------------------------------------------
# Feature groups. These are the "factors" shown in the explanations.
# ---------------------------------------------------------------------------
FACTOR_GROUPS = {
    "Recent form": ["fp_roll3", "fp_roll6", "fp_ewm", "fp_career_avg", "games_played"],
    "Usage & role": [f"{c}_roll3" for c in
                     ["targets", "carries", "target_share", "air_yards_share", "wopr", "carry_share",
                      "attempts", "snap_pct", "rz_carries", "gl_carries", "rz_targets", "gl_targets"]]
                    + ["snap_pct_last"],
    "Opportunity quality": ["exp_fp_roll3", "exp_fp_roll6", "fp_over_exp_roll6"],
    "Matchup": ["opp_allowed_avg", "opp_def_form", "opp_def_pass_epa", "opp_def_rush_epa",
                "opp_def_sack_rate", "opp_def_qb_hit_rate"],
    "Game script": ["spread_team", "total_line", "team_implied", "opp_implied", "team_off_form",
                    "team_def_form", "opp_off_form"],
    "Team offense": ["team_plays", "team_pass_rate", "team_off_pass_epa", "team_off_rush_epa"],
    "Teammate injuries": ["tm_loss_same_higher", "tm_loss_other", "tm_n_out", "tm_vac_targets",
                          "tm_vac_carries"],
    "Own injury status": ["own_miss_prob", "own_practice_level", "own_prev_out", "own_out_weeks4"],
    "QB situation": ["team_qb_form", "qb_change"],
    "Schedule & rest": ["rest_days", "opp_rest", "is_short_week", "is_post_bye", "is_div",
                        "is_primetime"],
    "Weather & venue": ["is_home", "is_dome", "temp", "wind"],
    "Age & workload": ["age", "years_exp", "touches_17", "career_touches"],
}
POS_FEATURES = [f"is_{p}" for p in POSITIONS]
FEATURES = [f for fs in FACTOR_GROUPS.values() for f in fs] + POS_FEATURES
INJURY_GROUPS = ["Teammate injuries", "Own injury status"]


# ---------------------------------------------------------------------------
# Team-game table (Vegas, rest, weather, play-by-play team profile, QB)
# ---------------------------------------------------------------------------
def build_team_games(sched, slim, starters):
    """One row per team per game, past and future."""
    s = sched.copy()
    if "game_type" in s.columns:
        s = s[s["game_type"] == "REG"]
    for c in ["season", "week"]:
        s[c] = s[c].astype("int64")

    def side(me, opp, is_home, sign):
        # spread_line > 0 means the home team is favored
        out = pd.DataFrame({
            "season": s["season"], "week": s["week"], "team": s[f"{me}_team"], "opp": s[f"{opp}_team"],
            "is_home": is_home,
            "pts_for": s[f"{me}_score"], "pts_against": s[f"{opp}_score"],
            "spread_team": sign * s["spread_line"], "total_line": s["total_line"],
            "team_implied": (s["total_line"] + sign * s["spread_line"]) / 2,
            "opp_implied": (s["total_line"] - sign * s["spread_line"]) / 2,
            "roof": s["roof"], "temp": s["temp"], "wind": s["wind"],
            "rest_days": s[f"{me}_rest"], "opp_rest": s[f"{opp}_rest"],
            "is_div": s["div_game"], "weekday": s["weekday"], "gametime": s["gametime"],
            "qb_sched": s[f"{me}_qb_id"],
        })
        return out

    tg = pd.concat([side("home", "away", 1, 1), side("away", "home", 0, -1)])
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)

    # --- venue / schedule flags ---
    tg["is_dome"] = tg["roof"].isin(["dome", "closed"]).astype(int)
    for c in ["temp", "wind", "rest_days", "opp_rest", "is_div"]:
        tg[c] = pd.to_numeric(tg[c], errors="coerce")
    tg["is_short_week"] = (tg["rest_days"] <= 5).astype(float).where(tg["rest_days"].notna())
    tg["is_post_bye"] = (tg["rest_days"] >= 13).astype(float).where(tg["rest_days"].notna())
    hour = pd.to_numeric(tg["gametime"].astype(str).str.slice(0, 2), errors="coerce")
    tg["is_primetime"] = (tg["weekday"].isin(["Thursday", "Monday"])
                          | ((tg["weekday"] == "Sunday") & (hour >= 20))).astype(int)

    # --- scoring form ---
    g = tg.groupby("team")
    tg["team_off_form"] = g["pts_for"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    tg["team_def_form"] = g["pts_against"].transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())

    # --- play-by-play team profile (offense tendencies; defense EPA, sacks, pressure) ---
    pbp_form_cols = []
    if slim is not None:
        sp = slim[slim["is_pass"]]
        sr = slim[~slim["is_pass"]]
        off = pd.DataFrame({
            "team_plays": slim.groupby(["season", "week", "posteam"]).size(),
            "team_pass_rate": slim.groupby(["season", "week", "posteam"])["is_pass"].mean(),
            "team_off_pass_epa": sp.groupby(["season", "week", "posteam"])["epa"].mean(),
            "team_off_rush_epa": sr.groupby(["season", "week", "posteam"])["epa"].mean(),
        }).reset_index().rename(columns={"posteam": "team"})
        dfn = pd.DataFrame({
            "def_pass_epa": sp.groupby(["season", "week", "defteam"])["epa"].mean(),
            "def_rush_epa": sr.groupby(["season", "week", "defteam"])["epa"].mean(),
            "def_sack_rate": sp.groupby(["season", "week", "defteam"])["is_sack"].mean(),
            "def_qb_hit_rate": sp.groupby(["season", "week", "defteam"])["qb_hit"].mean(),
        }).reset_index().rename(columns={"defteam": "team"})
        tg = tg.merge(off, on=["season", "week", "team"], how="left")
        tg = tg.merge(dfn, on=["season", "week", "team"], how="left")
        pbp_form_cols = ["team_plays", "team_pass_rate", "team_off_pass_epa", "team_off_rush_epa",
                         "def_pass_epa", "def_rush_epa", "def_sack_rate", "def_qb_hit_rate"]
        g = tg.groupby("team")
        for c in pbp_form_cols:   # lag them: a game only sees previous games
            tg[c] = g[c].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    else:
        for c in ["team_plays", "team_pass_rate", "team_off_pass_epa", "team_off_rush_epa",
                  "def_pass_epa", "def_rush_epa", "def_sack_rate", "def_qb_hit_rate"]:
            tg[c] = np.nan

    # --- starting QB (listed starter if known, else the previous game's QB) ---
    tg = tg.merge(starters, on=["team", "season", "week"], how="left")   # qb_actual
    g = tg.groupby("team")
    tg["qb_last"] = g["qb_actual"].transform(lambda x: x.ffill().shift(1))
    tg["qb_id"] = tg["qb_sched"].fillna(tg["qb_last"])
    tg["qb_change"] = ((tg["qb_id"] != tg["qb_last"]) & tg["qb_last"].notna()).astype(int)

    # --- opponent's version of the form columns ---
    opp = tg[["season", "week", "team", "team_off_form", "team_def_form",
              "def_pass_epa", "def_rush_epa", "def_sack_rate", "def_qb_hit_rate"]].rename(columns={
        "team": "opp", "team_off_form": "opp_off_form", "team_def_form": "opp_def_form",
        "def_pass_epa": "opp_def_pass_epa", "def_rush_epa": "opp_def_rush_epa",
        "def_sack_rate": "opp_def_sack_rate", "def_qb_hit_rate": "opp_def_qb_hit_rate"})
    tg = tg.merge(opp, on=["season", "week", "opp"], how="left")
    return tg


# ---------------------------------------------------------------------------
# Play-by-play opportunity features: red-zone usage and expected fantasy points
# ---------------------------------------------------------------------------
RUSH_BINS = [0, 1, 2, 3, 5, 8, 12, 20, 35, 50, 75, 100]
AIR_BINS = [-100, -1, 0, 5, 10, 15, 20, 25, 100]


def opportunity_features(slim, rules):
    """Per player-game: red-zone/goal-line touches and expected fantasy points.

    Expected points = what an average carry/target from that field position
    (or depth of target) is worth. It measures opportunity quality, not luck.
    """
    rec_pts = rules["off"]["rec"]
    rush = slim[(~slim["is_pass"]) & slim["rusher_id"].notna()].copy()
    rush["bin"] = pd.cut(rush["yardline_100"], RUSH_BINS, labels=False, include_lowest=True)
    rush["val"] = 0.1 * rush["yards_gained"].fillna(0) + 6 * rush["td"].fillna(0)
    rush["exp"] = rush.groupby("bin")["val"].transform("mean")
    rush["rz"] = (rush["yardline_100"] <= 20).astype(int)
    rush["gl"] = (rush["yardline_100"] <= 5).astype(int)
    r = rush.groupby(["rusher_id", "season", "week"]).agg(
        rz_carries=("rz", "sum"), gl_carries=("gl", "sum"), exp_rush=("exp", "sum"))
    r.index.names = ["id", "season", "week"]

    tgt = slim[slim["is_pass"] & (~slim["is_sack"]) & slim["receiver_id"].notna()].copy()
    tgt["abin"] = pd.cut(tgt["air_yards"].fillna(5), AIR_BINS, labels=False, include_lowest=True)
    tgt["zone"] = np.select([tgt["yardline_100"] <= 10, tgt["yardline_100"] <= 20], [2, 1], default=0)
    tgt["val"] = (rec_pts * tgt["complete"] + 0.1 * tgt["yards_gained"].fillna(0) * tgt["complete"]
                  + 6 * tgt["td"].fillna(0))
    tgt["exp"] = tgt.groupby(["abin", "zone"])["val"].transform("mean")
    tgt["rz"] = (tgt["yardline_100"] <= 20).astype(int)
    tgt["gl"] = (tgt["yardline_100"] <= 5).astype(int)
    t = tgt.groupby(["receiver_id", "season", "week"]).agg(
        rz_targets=("rz", "sum"), gl_targets=("gl", "sum"), exp_rec=("exp", "sum"))
    t.index.names = ["id", "season", "week"]

    out = r.join(t, how="outer").fillna(0).reset_index()
    out["exp_fp"] = out["exp_rush"] + out["exp_rec"]
    return out[["id", "season", "week", "rz_carries", "gl_carries", "rz_targets", "gl_targets", "exp_fp"]]


# ---------------------------------------------------------------------------
# Injury features
# ---------------------------------------------------------------------------
PRACTICE_LEVEL = {"Full Participation in Practice": 0, "Limited Participation in Practice": 1,
                  "Did Not Participate In Practice": 2}
PRACTICE_SHORT = {0: "full", 1: "limited", 2: "DNP"}
STATUS_SHORT = {"Out": "Out", "Doubtful": "Doubtful", "Questionable": "Q"}


def miss_probability(rs, ps):
    """Rough chance a listed player does not play, from game status + practice."""
    q = np.select([ps.eq("Did Not Participate In Practice"), ps.eq("Limited Participation in Practice"),
                   ps.eq("Full Participation in Practice")], [0.6, 0.4, 0.15], default=0.4)
    return np.select([rs.eq("Out"), rs.eq("Doubtful"), rs.eq("Questionable")], [1.0, 0.85, q], default=0.0)


def add_injury_features(panel, inj):
    inj = inj.copy()
    if "game_type" in inj.columns:
        inj = inj[inj["game_type"] == "REG"]
    inj = inj.rename(columns={"gsis_id": "id"}).dropna(subset=["id", "season", "week"])
    inj["season"] = inj["season"].astype("int64")
    inj["week"] = inj["week"].astype("int64")
    inj["miss_prob"] = miss_probability(inj["report_status"], inj["practice_status"])
    inj["practice_level"] = inj["practice_status"].map(PRACTICE_LEVEL).fillna(0).astype(int)
    inj = inj[inj["miss_prob"] > 0].copy()
    inj["status_short"] = inj["report_status"].map(STATUS_SHORT)
    inj["status_txt"] = inj["status_short"] + " (" + inj["practice_level"].map(PRACTICE_SHORT) + ")"
    inj = inj.sort_values("miss_prob").drop_duplicates(["id", "season", "week"], keep="last")

    # (a) the player's own status this week
    own = inj[["id", "season", "week", "miss_prob", "practice_level", "status_txt"]].rename(columns={
        "miss_prob": "own_miss_prob", "practice_level": "own_practice_level", "status_txt": "own_status"})
    panel = panel.merge(own, on=["id", "season", "week"], how="left")
    panel["own_miss_prob"] = panel["own_miss_prob"].fillna(0)
    panel["own_practice_level"] = panel["own_practice_level"].fillna(0)
    panel["own_status"] = panel["own_status"].fillna("")

    # (b) was he out recently? (returning from injury, or missing time)
    sev = inj.loc[inj["miss_prob"] >= 0.85, ["id", "season", "week"]].drop_duplicates()
    base = panel[["id", "season", "week"]]
    weeks_out = pd.Series(0.0, index=panel.index)
    for k in range(1, 5):
        shifted = sev.assign(week=sev["week"] + k, flag=1.0)
        hit = base.merge(shifted, on=["id", "season", "week"], how="left")["flag"].fillna(0.0)
        hit.index = panel.index
        if k == 1:
            panel["own_prev_out"] = hit
        weeks_out = weeks_out + hit
    panel["own_out_weeks4"] = weeks_out

    # (c) hurt teammates: how much recent production might leave the lineup?
    inj_sk = inj[inj["position"].isin(SKILL)].copy()
    inj_sk["t"] = inj_sk["season"] * 100 + inj_sk["week"]
    hist = panel.loc[panel["position"].isin(SKILL), ["id", "season", "week", "form", "tshare_form", "cshare_form"]].copy()
    hist["t"] = (hist["season"] * 100 + hist["week"]).astype("int64")
    hist = hist.dropna(subset=["form"]).sort_values("t")[["id", "t", "form", "tshare_form", "cshare_form"]].rename(
        columns={"form": "inj_form", "tshare_form": "inj_tshare", "cshare_form": "inj_cshare"})
    inj_sk = pd.merge_asof(inj_sk.sort_values("t"), hist, on="t", by="id",
                           direction="backward", allow_exact_matches=False)
    inj_sk = inj_sk.dropna(subset=["inj_form"]).rename(columns={
        "id": "inj_id", "position": "inj_pos", "miss_prob": "inj_miss",
        "full_name": "inj_name", "status_short": "inj_status"})
    inj_sk = inj_sk[["season", "week", "team", "inj_id", "inj_pos", "inj_miss", "inj_form",
                     "inj_tshare", "inj_cshare", "inj_name", "inj_status"]]

    me = panel.loc[panel["position"].isin(SKILL), ["id", "season", "week", "team", "position", "fp_roll3"]].copy()
    me["row"] = me.index
    pairs = me.merge(inj_sk, on=["season", "week", "team"])
    pairs = pairs[pairs["inj_id"] != pairs["id"]]
    same = pairs["inj_pos"] == pairs["position"]
    higher = pairs["inj_form"] > pairs["fp_roll3"].fillna(0)      # a bigger scorer than me
    w = pairs["inj_miss"] * pairs["inj_form"]                      # expected points leaving the lineup
    pairs["a"] = np.where(same & higher, w, 0.0)
    pairs["c"] = np.where(~same, w, 0.0)
    pairs["n"] = (pairs["inj_miss"] >= 0.85).astype(int)
    # share of the team's targets / carries that hurt teammates normally take (weighted by chance they miss)
    pairs["vt"] = pairs["inj_miss"] * pairs["inj_tshare"].fillna(0)
    pairs["vc"] = pairs["inj_miss"] * pairs["inj_cshare"].fillna(0)
    agg = pairs.groupby("row")[["a", "c", "n", "vt", "vc"]].sum()
    agg.columns = ["tm_loss_same_higher", "tm_loss_other", "tm_n_out", "tm_vac_targets", "tm_vac_carries"]
    panel = panel.join(agg)
    for c in agg.columns:
        panel[c] = panel[c].fillna(0)

    # readable list for explanations: "Name (Out), Name (Q)"
    rel = pairs[(pairs["inj_miss"] >= 0.3) & (pairs["inj_form"] >= 4)].sort_values("inj_form", ascending=False)
    rel = rel.assign(txt=rel["inj_name"].astype(str) + " (" + rel["inj_status"].astype(str) + ")")
    desc = rel.groupby("row")["txt"].apply(lambda s: ", ".join(s.head(3)))
    panel["tm_inj_desc"] = desc.reindex(panel.index).fillna("")
    return panel


# ---------------------------------------------------------------------------
def next_unplayed_weeks(sched):
    """Weeks to project: the first week with an unplayed game, plus the following
    week once that one is at least half played (e.g. Monday night of week 12 ->
    projects the rest of week 12 and all of week 13)."""
    s = sched[sched["game_type"] == "REG"]
    un = s[s["home_score"].isna()].sort_values(["season", "week"])
    if un.empty:
        return []
    ns, nw = int(un.iloc[0]["season"]), int(un.iloc[0]["week"])
    games = s[(s["season"] == ns) & (s["week"] == nw)]
    weeks = [(ns, nw)]
    if games["home_score"].notna().mean() >= 0.5 and \
            ((s["season"] == ns) & (s["week"] == nw + 1)).any():
        weeks.append((ns, nw + 1))
    return weeks


def build_features(include_future=True, verbose=True, return_tables=False):
    log = print if verbose else (lambda *a, **k: None)
    log("Building features (takes a minute)...")
    rules = scoring.get_rules()
    weekly = pd.read_csv(DATA / "weekly.csv", low_memory=False)
    sched = pd.read_csv(DATA / "schedules.csv", low_memory=False)
    inj = pd.read_csv(DATA / "injuries.csv", low_memory=False)
    tstats = pd.read_csv(DATA / "team_stats.csv", low_memory=False)
    ros = pd.read_csv(DATA / "rosters.csv", low_memory=False)
    snaps = pd.read_csv(DATA / "snap_counts.csv", low_memory=False)
    weekly = fix_teams(weekly, ["team", "opponent_team"])
    sched = fix_teams(sched, ["home_team", "away_team"])
    inj = fix_teams(inj, ["team"])
    tstats = fix_teams(tstats, ["team", "opponent_team"])
    slim = pd.read_csv(DATA / "pbp_slim.csv", low_memory=False) if (DATA / "pbp_slim.csv").exists() else None
    if slim is not None:
        slim = fix_teams(slim, ["posteam", "defteam"])
        slim["is_pass"] = slim["is_pass"].astype(bool)
        slim["is_sack"] = slim["is_sack"].astype(bool)
    else:
        log("  [warn] data/pbp_slim.csv missing: skipping play-by-play features")

    # ---- players: QB/RB/WR/TE + kickers ----
    weekly = weekly[weekly["season_type"] == "REG"].copy()
    weekly = weekly.rename(columns={"player_id": "id", "player_display_name": "name"})
    players = weekly[weekly["position"].isin(SKILL + ["K"])].copy()
    is_k = players["position"] == "K"
    players["fp"] = scoring.offense_points(players, rules["off"])
    players.loc[is_k, "fp"] = scoring.kicker_points(players[is_k], rules["k"])
    team_carries = players.groupby(["team", "season", "week"])["carries"].transform("sum")
    players["carry_share"] = players["carries"] / team_carries.replace(0, np.nan)
    keep = ["id", "name", "team", "opponent_team", "season", "week", "position", "fp",
            "carries", "receptions"] + [c for c in
            ["targets", "target_share", "air_yards_share", "wopr", "attempts", "carry_share"] if c in players.columns]
    players = players[keep]

    # starting QB each team-week (most pass attempts)
    qbs = players[players["position"] == "QB"].sort_values("attempts")
    starters = (qbs.groupby(["team", "season", "week"]).tail(1)[["team", "season", "week", "id"]]
                .rename(columns={"id": "qb_actual"}))

    tg = build_team_games(sched, slim, starters)

    # ---- play-by-play opportunity features ----
    if slim is not None:
        opp_f = opportunity_features(slim, rules)
        players = players.merge(opp_f, on=["id", "season", "week"], how="left")
        for c in ["rz_carries", "gl_carries", "rz_targets", "gl_targets", "exp_fp"]:
            players[c] = players[c].fillna(0)

    # ---- snap share (snap counts use PFR ids; the roster table maps them to GSIS ids) ----
    idmap = (ros.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]])
    sn = snaps[snaps["game_type"] == "REG"] if "game_type" in snaps.columns else snaps
    sn = sn.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    sn = (sn.rename(columns={"gsis_id": "id", "offense_pct": "snap_pct"})
            .drop_duplicates(["id", "season", "week"])[["id", "season", "week", "snap_pct"]])
    players = players.merge(sn, on=["id", "season", "week"], how="left")
    log(f"  snap share found for {players.loc[players['position'].isin(SKILL), 'snap_pct'].notna().mean():.1%} of skill rows")

    # ---- team defenses (DST) ----
    if "season_type" in tstats.columns:
        tstats = tstats[tstats["season_type"] == "REG"]
    if "opponent_team" in tstats.columns:
        tstats = tstats.drop(columns=["opponent_team"])
    d = tstats.merge(tg[["season", "week", "team", "opp", "pts_against"]],
                     on=["season", "week", "team"], how="inner").dropna(subset=["pts_against"])
    dst = pd.DataFrame({
        "id": "DST_" + d["team"], "name": d["team"] + " DST", "team": d["team"],
        "opponent_team": d["opp"], "season": d["season"], "week": d["week"],
        "position": "DST", "fp": scoring.dst_points(d, rules["dst"])})

    panel = pd.concat([players, dst], ignore_index=True)
    panel = panel.dropna(subset=["fp"])
    panel["is_future"] = False

    # ---- placeholder rows for the next unplayed week ----
    targets = next_unplayed_weeks(sched) if include_future else []
    if targets:
        last = panel.sort_values(["season", "week"]).groupby("id").tail(1)
        pieces = []
        for ns, nw in targets:
            recent = ((last["season"] == ns) & (last["week"] >= nw - 5)) | \
                     ((nw <= 5) & (last["season"] == ns - 1) & (last["week"] >= 14))
            fut = last.loc[recent, ["id", "name", "team", "position"]].copy()
            fut["season"], fut["week"] = ns, nw
            todo = tg[(tg["season"] == ns) & (tg["week"] == nw) & tg["pts_for"].isna()]
            playing = fut.merge(todo[["season", "week", "team", "opp"]],
                                on=["season", "week", "team"], how="inner")
            playing["is_bye"] = False
            pieces.append(playing.rename(columns={"opp": "opponent_team"}))
            log(f"  projecting {ns} week {nw}: {playing['id'].nunique()} players/defenses with an unplayed game")
            # Players whose team has no game at all this week (bye) get a row too, with no
            # opponent. It is never projected; it holds their features as of this week so
            # later weeks can be projected for them (see outlook.py).
            has_game = set(tg.loc[(tg["season"] == ns) & (tg["week"] == nw), "team"])
            bye = fut[~fut["team"].isin(has_game)].copy()
            bye["opponent_team"] = np.nan
            bye["is_bye"] = True
            pieces.append(bye)
        fut = pd.concat(pieces, ignore_index=True)
        fut["fp"] = np.nan
        fut["is_future"] = True
        panel = pd.concat([panel, fut], ignore_index=True)
    panel["is_bye"] = panel["is_bye"].astype("boolean").fillna(False).astype(bool) \
        if "is_bye" in panel.columns else False

    for c in USAGE_RAW + ["receptions", "carries", "target_share", "carry_share"]:
        if c not in panel.columns:
            panel[c] = np.nan
    panel = panel.sort_values(["id", "season", "week"]).reset_index(drop=True)

    # ---- rolling form (past games only) ----
    g = panel.groupby("id")
    panel["fp_roll3"] = g["fp"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    panel["fp_roll6"] = g["fp"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    panel["fp_ewm"] = g["fp"].transform(lambda s: s.shift(1).ewm(halflife=3, min_periods=1).mean())
    panel["fp_career_avg"] = g["fp"].transform(lambda s: s.shift(1).expanding().mean())
    panel["games_played"] = g.cumcount()
    for c in USAGE_RAW:
        panel[f"{c}_roll3"] = g[c].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    panel["snap_pct_last"] = g["snap_pct"].shift(1)
    panel["exp_fp_roll6"] = g["exp_fp"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    panel["fp_minus_exp"] = panel["fp"] - panel["exp_fp"]
    panel["fp_over_exp_roll6"] = panel.groupby("id")["fp_minus_exp"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    # includes the current game; only used to look up injured players' form strictly BEFORE a week
    panel["form"] = g["fp"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    panel["tshare_form"] = g["target_share"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    panel["cshare_form"] = g["carry_share"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    # wear: recent and career touches (carries + receptions), previous games only
    panel["touches"] = panel["carries"].fillna(0) + panel["receptions"].fillna(0)
    g = panel.groupby("id")
    panel["touches_17"] = g["touches"].transform(lambda s: s.shift(1).rolling(17, min_periods=1).sum())
    panel["career_touches"] = g["touches"].transform(lambda s: s.shift(1).expanding().sum())

    # ---- opponent strength: points the opponent allows to this position ----
    keys = ["opponent_team", "position", "season", "week"]
    opp = panel.groupby(keys)["fp"].mean().reset_index().sort_values(keys)
    opp["opp_allowed_avg"] = opp.groupby(["opponent_team", "position"])["fp"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    panel = panel.merge(opp.drop(columns="fp"), on=keys, how="left")

    # ---- Vegas lines, venue, rest, team tendencies, QB ----
    team_cols = ["is_home", "spread_team", "total_line", "team_implied", "opp_implied", "team_off_form",
                 "team_def_form", "opp_off_form", "opp_def_form", "opp_def_pass_epa", "opp_def_rush_epa",
                 "opp_def_sack_rate", "opp_def_qb_hit_rate", "team_plays", "team_pass_rate",
                 "team_off_pass_epa", "team_off_rush_epa", "is_dome", "temp", "wind", "rest_days",
                 "opp_rest", "is_short_week", "is_post_bye", "is_div", "is_primetime", "qb_id", "qb_change"]
    panel = panel.merge(tg[["season", "week", "team"] + team_cols], on=["season", "week", "team"], how="left")
    log(f"  schedule match rate: {panel['team_implied'].notna().mean():.1%}")

    # QB situation: the team's starting QB's own recent form
    qbf = (panel.loc[panel["position"] == "QB", ["id", "season", "week", "fp_roll6"]]
           .rename(columns={"id": "qb_id", "fp_roll6": "team_qb_form"}))
    panel = panel.merge(qbf, on=["qb_id", "season", "week"], how="left")

    # ---- age and experience ----
    ros = ros.dropna(subset=["gsis_id"])
    if "week" in ros.columns:
        ros = ros.sort_values(["season", "week"])
    ros_s = (ros.drop_duplicates(["season", "gsis_id"], keep="last")[["season", "gsis_id", "years_exp"]]
             .rename(columns={"gsis_id": "id"}))
    birth = (ros.dropna(subset=["birth_date"]).drop_duplicates("gsis_id", keep="last")[["gsis_id", "birth_date"]]
             .rename(columns={"gsis_id": "id"}))
    panel = panel.merge(ros_s, on=["season", "id"], how="left").merge(birth, on="id", how="left")
    start = pd.to_datetime(panel["season"].astype(str) + "-09-01")
    panel["age"] = (start - pd.to_datetime(panel["birth_date"], errors="coerce")).dt.days / 365.25
    panel = panel.drop(columns=["birth_date"])

    # ---- injuries ----
    panel = panel.reset_index(drop=True)
    panel = add_injury_features(panel, inj)
    played = panel[~panel["is_future"]]
    log(f"  rows with own injury tag: {(played['own_miss_prob'] > 0).mean():.1%}")
    log(f"  rows with hurt bigger-scorer teammate: {(played['tm_loss_same_higher'] > 0).mean():.1%}")

    for p in POSITIONS:
        panel[f"is_{p}"] = (panel["position"] == p).astype(int)
    for f in FEATURES:
        if f not in panel.columns:
            panel[f] = np.nan
    panel = panel.dropna(subset=["fp_roll3"]).reset_index(drop=True)
    log(f"  final table: {len(panel)} rows ({int(panel['is_future'].sum())} for the upcoming week), "
        f"{len(FEATURES)} features")
    if return_tables:
        # Team-level tables for multi-week projections (outlook.py): one row per team per
        # scheduled game (rolling stats use only earlier games), and points allowed to
        # each position per game.
        return panel, {"team_games": tg, "opp_allowed": opp}
    return panel