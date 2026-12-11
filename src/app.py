"""Streamlit interface for Film Room, the AI fantasy football assistant.

Run from the project root:
    streamlit run src/app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import json
import os
import time

import content
import trades
from charts import (contribution_chart, error_chart, factor_impact_chart, hit_rate_chart,
                    margin_chart, outlook_chart, range_chart, range_rows, ros_chart,
                    trade_week_chart, _domain)
from injuries import get_availability
from display import (MATCHUP_FILL, MATCHUP_LETTER, MATCHUP_TEXT, add_matchup_columns,
                     matchup_label, opp_label, player_label, points_unit, team_name)
from explain import compare, headline, player_reasons
from features import FACTOR_GROUPS, POSITIONS, build_features
from outlook import schedule_summary
from league_sync import (YAHOO_TOKEN_FILE, LeagueSyncError, fetch_espn, fetch_matchups,
                         fetch_sleeper, fetch_yahoo, load_id_table, load_yahoo_token,
                         map_players, save_yahoo_token, sleeper_user_leagues, yahoo_auth_url,
                         yahoo_exchange_code, yahoo_user_leagues)
from lineup import FLEX_POSITIONS, SLOT_LABELS, recommend_lineup
from predict_week import default_week, predict_week, predict_weeks, projectable_weeks
from strategy import (STRATEGIES, Simulation, choose_lineup, close_calls, starter_ids,
                      suggest_pickups)

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # the feature pipeline reads data/ relative to the project root
DATA_DIR = ROOT / "data"
DATA_FILES = ["weekly", "schedules", "injuries", "team_stats", "snap_counts", "rosters",
              "pbp_slim"]
MODEL_PATH = ROOT / "models" / "model.joblib"

STRATEGY_HELP = {
    "Auto": "Maximize your chance of winning if you enter an opponent; otherwise Balanced.",
    "Balanced": "Highest total projected points.",
    "Safe": "Highest floors. Good when you're favored and just need to avoid a dud.",
    "Upside": "Highest ceilings. Good when you're an underdog and need a big week.",
}

st.set_page_config(page_title="Film Room", layout="wide")


# ---------- Cached data loading ----------

@st.cache_resource(show_spinner="Building features from play-by-play, Vegas lines, snaps "
                                "and injury reports (about a minute the first time)...")
def get_panel_and_tables():
    return build_features(include_future=True, verbose=False, return_tables=True)


def get_panel():
    return get_panel_and_tables()[0]


@st.cache_data(show_spinner=False)
def load_model_info():
    bundle = joblib.load(MODEL_PATH)
    if "models" not in bundle:
        return None
    return {"trained_through": bundle["trained_through"],
            "scoring": bundle["scoring"],
            "test_start": bundle.get("test_start"),
            "test_mae": bundle.get("test_mae"),
            "baseline_mae": bundle.get("baseline_mae"),
            "coverage": bundle.get("test_range_coverage"),
            "horizon": bundle.get("horizon_backtest"),
            "evaluation": bundle.get("evaluation")}


@st.cache_data(show_spinner="Projecting the rest of the regular season...")
def get_ros_weekly(season, week):
    """Every player's remaining regular-season weeks (one pass)."""
    panel_, tables_ = get_panel_and_tables()
    out, _, _ = predict_weeks(season, week, None, panel=panel_, tables=tables_,
                              model_path=MODEL_PATH)
    return out


@st.cache_data(show_spinner=False, ttl=3600)
def get_status(season, week):
    """Injury / roster status for every player, including those on bye this week."""
    a = get_availability(season, week)
    return dict(zip(a["player_id"], a["injury_status"]))


@st.cache_resource(show_spinner="Valuing every player's rest of season...")
def get_trade_model(season, week, end_week, ir_return_after):
    """Value table, simulated outcomes, ROS values and a lineup evaluator (cached)."""
    weekly = get_ros_weekly(season, week)
    weights = trades.ros_weights((model_info.get("horizon") or {}).get("rows"),
                                 weekly["horizon"].unique())
    table = trades.value_table(weekly, get_status(season, week), weights, end_week,
                               ir_return_after)
    draws = trades.OutcomeDraws(table)
    ros = trades.add_trade_prices(trades.ros_values(table, draws))
    return {"table": table, "draws": draws, "ros": ros, "premiums": trades.premium_map(ros),
            "weights": weights}


@st.cache_data(show_spinner="Looking for trade targets...")
def find_trades(season, week, end_week, ir_return_after, slots, my_ids, rosters, candidates,
                upcoming):
    """Holes, surplus, targets and packages (cached on plain inputs)."""
    tm = get_trade_model(season, week, end_week, ir_return_after)
    ev = trades.LineupEvaluator(tm["table"], list(slots))
    my = trades.Roster("You", tuple(my_ids))
    roster_objs = {name: trades.Roster(name, tuple(ids)) for name, ids in rosters}
    owners = {p: name for name, ids in rosters for p in ids}
    status = get_status(season, week)
    ctx = (get_projections(season, week).set_index("player_id")
           [["fp_roll3", "projected", "fp_over_exp_roll6", "tm_inj_desc", "tm_vac_targets",
             "tm_vac_carries"]].to_dict("index"))
    sur = trades.surplus_players(my, ev, tm["ros"])
    cap = trades.trade_capacity(sur, tm["table"]["week"].nunique())
    holes = trades.roster_holes(my, ev, tm["ros"], candidates, cap)
    targets = trades.find_targets(my, ev, tm["ros"], holes, candidates, tm["table"], context=ctx,
                                  owners=owners, upcoming_opponent=upcoming, status=status)
    packages = trades.propose_packages(my, targets, sur, ev, tm["draws"], tm["table"],
                                       rosters=roster_objs, status=status,
                                       premiums=tm["premiums"])
    hints = {pid: trades.streak_hint(c) for pid, c in ctx.items()}
    return {"surplus": sur, "capacity": cap, "holes": holes, "targets": targets,
            "packages": packages, "hints": {k: v for k, v in hints.items() if v}}


@st.cache_data(show_spinner="Projecting the next few weeks...")
def get_outlook(season, week, n_weeks=4):
    """Every player's next n_weeks (one pass; filtered to the roster on display)."""
    panel_, tables_ = get_panel_and_tables()
    out, _, _ = predict_weeks(season, week, n_weeks, panel=panel_, tables=tables_,
                              model_path=MODEL_PATH)
    return out


@st.cache_data(show_spinner="Projecting players, explaining projections and checking "
                            "injury reports...")
def get_projections(season, week):
    out, _, _ = predict_week(season, week, panel=get_panel(), model_path=MODEL_PATH,
                             verbose=False)
    return out


@st.cache_resource(show_spinner="Simulating the week...")
def get_simulation(season, week):
    return Simulation(get_projections(season, week))


@st.cache_data(show_spinner=False)
def player_options(season):
    """Everyone who played this season or last (plus every team defense), so bye-week
    players can still be picked."""
    panel = get_panel()
    recent = panel[panel["season"] >= season - 1].sort_values(["season", "week"])
    last = (recent.groupby("id").tail(1)
            .rename(columns={"id": "player_id", "name": "player_display_name"})
            .sort_values("player_display_name"))
    labels = [player_label(n, p, t) for n, p, t in
              zip(last["player_display_name"], last["position"], last["team"])]
    return (dict(zip(last["player_id"], labels)),
            last.set_index("player_id")[["player_display_name", "position", "team"]])


# ---------- Formatting helpers ----------

COL_CONFIG = {
    "slot": "Slot",
    "player_display_name": "Player",
    "position": "Pos",
    "matchup": st.column_config.TextColumn(
        "Matchup", help="Player's team first. 'vs' = home game, '@' = away game. "
                        "LA is the Rams, LAC the Chargers."),
    "projected": st.column_config.NumberColumn("Projected", format="%.1f"),
    "median": st.column_config.NumberColumn("Median", format="%.1f",
                                            help="50th percentile outcome"),
    "floor": st.column_config.NumberColumn("Floor", format="%.1f",
                                           help="10th percentile: a bad week"),
    "ceiling": st.column_config.NumberColumn("Ceiling", format="%.1f",
                                             help="90th percentile: a great week"),
    "risk": st.column_config.TextColumn("Risk", help="Range of outcomes compared with "
                                        "similar players at the position"),
    "why": "Why",
    "injury_status": "Status",
    "actual": st.column_config.NumberColumn("Actual", format="%.1f"),
}
PLAYER_COLS = ["player_display_name", "position", "matchup",
               "projected", "floor", "ceiling", "risk", "why", "injury_status"]


def with_why(df):
    df = df.copy()
    if not df.empty:
        df["why"] = [headline(r) if pd.notna(r.get("projected")) else ""
                     for _, r in df.iterrows()]
    return df


def for_display(df):
    """Table-ready copy: a "DET @ ATL" matchup column, team defenses named
    "Detroit Lions D/ST", and readable slot names."""
    if df.empty:
        return df.assign(matchup=pd.Series(dtype=str))
    df = add_matchup_columns(df.reindex(columns=list(df.columns) + [
        c for c in ["team", "opponent_team", "is_home"] if c not in df]))
    is_dst = df["position"] == "DST"
    df.loc[is_dst, "player_display_name"] = [f"{team_name(t)} D/ST" for t in df.loc[is_dst, "team"]]
    if "slot" in df:
        df["slot"] = df["slot"].map(lambda s: SLOT_LABELS.get(s, s))
    return df


def show_table(df, cols, **kw):
    st.dataframe(for_display(df).reindex(columns=cols), column_config=COL_CONFIG,
                 hide_index=True, width="stretch", **kw)


def why_panel(row, level, theme):
    """"Why this projection": factor contributions as a diverging bar chart, with one
    sentence per factor (in the same order) at the chosen explanation level."""
    name = (f"{team_name(row['team'])} D/ST" if row["position"] == "DST"
            else row["player_display_name"])
    parts = player_reasons(row, level)
    st.markdown(f"#### {name} · {matchup_label(row['team'], row['opponent_team'], row.get('is_home'))}")
    st.markdown(parts["summary"])
    factors = sorted(parts["factors"], key=lambda f: -f[1])      # same order as the chart
    if factors:
        typical = row.get("typical")
        title = (f"Typical {content.pos_word(row['position'])}: {typical:.1f} → this projection: "
                 f"{row['projected']:.1f}" if pd.notna(typical) else "Factor effects")
        st.altair_chart(contribution_chart(factors, content.pos_word(row["position"]), theme, title),
                        width="stretch")
        st.caption(content.WHY_PANEL_INTRO[level])
        st.markdown("\n".join(f"- **{c:+.1f} · {g}**: {s}" for g, c, s in factors))
    st.markdown(parts["range"])
    if parts["injury"]:
        st.warning(parts["injury"])


def chart_theme():
    """'dark' or 'light', from the viewer's Streamlit theme."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # noqa: BLE001 - older Streamlit / tests: fall back to light
        return "light"


def pct(x):
    return f"{x:.0%}" if x is not None else "-"


# ---------- League sync ----------

CONNECTION_FILE = DATA_DIR / "league_connection.json"
PLATFORM_NAMES = {"sleeper": "Sleeper", "espn": "ESPN", "yahoo": "Yahoo"}


def load_connection():
    try:
        return json.loads(CONNECTION_FILE.read_text())
    except (OSError, ValueError):
        return None


def save_connection(conn):
    DATA_DIR.mkdir(exist_ok=True)
    CONNECTION_FILE.write_text(json.dumps(conn))


@st.cache_data(ttl=86400, show_spinner=False)
def id_table():
    return load_id_table()


def yahoo_token():
    return st.session_state.get("yahoo_token") or load_yahoo_token()


def connect_league(conn, set_team=True):
    """Fetch a league into session state. Raises LeagueSyncError on user-fixable problems.
    set_team=False leaves the team picker alone (it may already be on screen)."""
    platform = conn["platform"]
    if platform == "sleeper":
        league, creds = fetch_sleeper(conn["league_id"]), {}
    elif platform == "espn":
        creds = {"espn_s2": conn.get("espn_s2"), "swid": conn.get("swid")}
        league = fetch_espn(conn["league_id"], conn["season"], **creds)
    else:
        token = yahoo_token()
        if not token:
            raise LeagueSyncError("Sign in to Yahoo first.")
        league, creds = fetch_yahoo(token, conn["league_id"]), {"token": token}
        if conn.get("remember"):
            save_yahoo_token(token)                     # may have been refreshed
    st.session_state.update(league=league, league_creds=creds, league_conn=conn,
                            league_fetched_at=time.time(), league_error=None)
    if set_team:
        team_ids = {t.team_id for t in league.teams}
        if conn.get("team_id") in team_ids:
            st.session_state["league_team"] = conn["team_id"]
        elif st.session_state.get("league_team") not in team_ids:
            st.session_state.pop("league_team", None)


def autoload_league():
    """Reconnect a remembered league once per browser session (before the sidebar draws,
    so the league's lineup settings apply right away)."""
    if "league" in st.session_state or st.session_state.get("league_autoload_done"):
        return
    st.session_state["league_autoload_done"] = True
    conn = load_connection()
    if conn:
        try:
            with st.spinner("Reconnecting to your league..."):
                connect_league(conn)
        except LeagueSyncError as e:
            st.session_state["league_error"] = f"Couldn't reconnect to your saved league: {e}"


# Button callbacks run before the page redraws, so they may change widget state
def refresh_league():
    conn = {**st.session_state.get("league_conn", {}),
            "team_id": st.session_state.get("league_team")}
    try:
        connect_league(conn, set_team=False)
    except LeagueSyncError as e:
        st.session_state["league_error"] = f"Refresh failed: {e}"


def disconnect_league():
    for k in ["league", "league_creds", "league_conn", "league_fetched_at", "league_team",
              "league_applied", "league_rosters", "league_error"]:
        st.session_state.pop(k, None)
    CONNECTION_FILE.unlink(missing_ok=True)


def league_connect_form(season):
    """Platform picker + credentials. Returns nothing; connects on 'Connect'."""
    platform = st.radio("Platform", list(PLATFORM_NAMES), horizontal=True, key="sync_platform",
                        format_func=PLATFORM_NAMES.get)
    conn = None
    if platform == "sleeper":
        c1, c2 = st.columns(2)
        league_id = c1.text_input(
            "League ID", key="sleeper_league_id",
            help="The long number in your league's web address: sleeper.com/leagues/<ID>/... "
                 "In the app it's under League → Settings → General.")
        username = c2.text_input("...or find it with your Sleeper username", key="sleeper_user")
        if username and not league_id:
            try:
                leagues = sleeper_user_leagues(username, season)
                if leagues:
                    picked = st.selectbox("Your leagues", leagues, format_func=lambda x: x[1],
                                          key="sleeper_pick")
                    league_id = picked[0]
                else:
                    st.warning(f"No {season} leagues found for {username}.")
            except LeagueSyncError as e:
                st.error(str(e))
        conn = {"platform": "sleeper", "league_id": league_id}

    elif platform == "espn":
        league_id = st.text_input("League ID", key="espn_league_id",
                                  help="The leagueId=... number in your ESPN league's web address.")
        st.caption("Private leagues only: copy two cookies from a browser where you're logged "
                   "in to ESPN (Developer tools → Application/Storage → Cookies → espn.com).")
        c1, c2 = st.columns(2)
        espn_s2 = c1.text_input("espn_s2 cookie", type="password", key="espn_s2")
        swid = c2.text_input("SWID cookie", type="password", key="espn_swid",
                             help="Looks like {XXXXXXXX-XXXX-...}; include the braces.")
        conn = {"platform": "espn", "league_id": league_id, "season": int(season),
                "espn_s2": espn_s2 or None, "swid": swid or None}

    else:
        token = yahoo_token()
        if not token:
            st.markdown(
                "Yahoo requires a one-time sign-in through a Yahoo developer app:\n"
                "1. Create an app at **developer.yahoo.com/apps/create**: application type "
                "*Installed Application*, redirect URI `oob`, API permission *Fantasy Sports: Read*.\n"
                "2. Paste its Client ID and Client Secret below, click **Approve on Yahoo**, "
                "and paste the code Yahoo shows you.")
            c1, c2 = st.columns(2)
            cid = c1.text_input("Client ID", value=os.environ.get("YAHOO_CLIENT_ID", ""),
                                key="yahoo_cid")
            secret = c2.text_input("Client Secret", type="password", key="yahoo_secret",
                                   value=os.environ.get("YAHOO_CLIENT_SECRET", ""))
            if cid:
                st.link_button("Approve on Yahoo", yahoo_auth_url(cid))
            code = st.text_input("Code from Yahoo", key="yahoo_code")
            if st.button("Sign in to Yahoo", disabled=not (cid and secret and code)):
                try:
                    token = yahoo_exchange_code(cid, secret, code)
                    st.session_state["yahoo_token"] = token
                    if st.session_state.get("sync_remember", True):
                        save_yahoo_token(token)
                    st.rerun()
                except LeagueSyncError as e:
                    st.error(str(e))
        else:
            c1, c2 = st.columns([3, 1])
            c1.caption("Signed in to Yahoo.")
            if c2.button("Sign out"):
                st.session_state.pop("yahoo_token", None)
                YAHOO_TOKEN_FILE.unlink(missing_ok=True)
                st.rerun()
            league_id = None
            try:
                if "yahoo_leagues" not in st.session_state:
                    st.session_state["yahoo_leagues"] = yahoo_user_leagues(token)
                leagues = st.session_state["yahoo_leagues"]
                if leagues:
                    league_id = st.selectbox("Your leagues", leagues, format_func=lambda x: x[1],
                                             key="yahoo_pick")[0]
            except LeagueSyncError as e:
                st.error(str(e))
            league_id = st.text_input("...or League ID", key="yahoo_league_id",
                                      help="The number after /f1/ in your Yahoo league's web "
                                           "address.") or league_id
            conn = {"platform": "yahoo", "league_id": league_id}

    remember = st.checkbox("Remember this league on this computer", value=True,
                           key="sync_remember",
                           help="Saved in data/league_connection.json, which isn't committed to "
                                "git. Includes ESPN cookies if you entered them.")
    if conn and conn.get("league_id") and st.button("Connect", type="primary"):
        conn["remember"] = remember
        try:
            with st.spinner("Loading your league..."):
                connect_league(conn)
            if remember:
                save_connection(conn)
            st.rerun()
        except LeagueSyncError as e:
            st.error(str(e))


def league_panel(season, week, player_info):
    """League sync UI. Returns (rosters by team id, my team id, opponent team id) when a
    league is synced and a team is chosen, else None."""
    league = st.session_state.get("league")
    if league is None:
        st.subheader("Connect your league")
        st.caption("Sync a Sleeper, ESPN or Yahoo league to fill in your roster, this week's "
                   "opponent, your league's free agents and lineup slots automatically. "
                   "Prefer to type your roster? Use the My lineup tab instead.")
    else:
        st.subheader(f"{league.name} ({PLATFORM_NAMES[league.platform]})")
    with st.container():
        if st.session_state.get("league_error"):
            st.warning(st.session_state["league_error"])
        if league is None:
            league_connect_form(season)
            return None

        teams = {t.team_id: t for t in league.teams}
        team_id = st.selectbox("Which team is yours?", list(teams), index=None,
                               format_func=lambda t: f"{teams[t].name} ({teams[t].owner})",
                               key="league_team", placeholder="Choose your team")
        conn = st.session_state.get("league_conn", {})
        if team_id and conn.get("remember") and conn.get("team_id") != team_id:
            conn["team_id"] = team_id
            save_connection(conn)

        # Map platform players to model ids (once per fetch)
        fetched = st.session_state["league_fetched_at"]
        cached = st.session_state.get("league_rosters")
        if not cached or cached[0] != fetched:
            known = player_info.reset_index()
            st.session_state["league_rosters"] = (fetched, *map_players(league, known, id_table()))
        _, rosters, unmatched = st.session_state["league_rosters"]

        opp_id = None
        if team_id:
            try:
                fetch_matchups(league, week, st.session_state.get("league_creds"))
                opp_id = league.opponent_id(team_id, week)
            except LeagueSyncError as e:
                st.warning(f"Couldn't load week {week} matchups: {e}")

        # Status and warnings
        notes = []
        if team_id:
            opp = f"**{teams[opp_id].name}**" if opp_id in teams else "no opponent (bye or not scheduled)"
            notes.append(f"Week {week}: you play {opp}.")
        if league.season != season:
            notes.append(f"This league is from the {league.season} season; rosters are shown as "
                         "they are on the platform now.")
        if league.scoring_name() != model_info["scoring"]:
            want = {"ppr": "PPR", "half": "half-PPR", "std": "standard"}.get(
                league.scoring_name(), f"{league.rec_points} points per reception")
            notes.append(f"Your league uses **{want}** scoring but the model was trained for "
                         f"{scoring_label}. For accurate projections set `FF_SCORING` "
                         "(ppr/half/std) and re-run `train_model.py`.")
        if league.unsupported_slots:
            notes.append("Lineup slots the model doesn't cover are ignored: "
                         + ", ".join(sorted(set(league.unsupported_slots))) + ".")
        if unmatched:
            shown = ", ".join(unmatched[:8]) + (f", and {len(unmatched) - 8} more"
                                                if len(unmatched) > 8 else "")
            notes.append(f"{len(unmatched)} rostered players have no projections (no recent "
                         f"NFL games or not in the player-id table): {shown}.")
        for n in notes:
            st.caption(n)

        c1, c2, _ = st.columns([1, 1, 3])
        c1.button("Refresh league", on_click=refresh_league,
                  help="Re-download rosters (after trades or waivers)")
        c2.button("Disconnect", on_click=disconnect_league)

    if not team_id:
        return None
    return rosters, team_id, opp_id


# ---------- Setup checks ----------

def log(msg):
    """Write a progress line (with this process's peak memory) to the server log."""
    import resource
    import sys
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[film-room] {msg} (peak memory {mb:.0f} MB)", file=sys.stderr, flush=True)


def download_data():
    """Fetch the nflverse tables by running load_data.py (used on first start of a fresh deployment)."""
    import subprocess
    import sys
    log("data files missing, starting download")
    # Output is not captured, so the download's progress shows up in the server log
    result = subprocess.run([sys.executable, "-u", str(ROOT / "src" / "load_data.py")], cwd=ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"load_data.py exited with code {result.returncode} "
                           "(see the app log for the reason)")
    log("download finished")


log("app script started")
missing_files = [f for f in DATA_FILES if not (DATA_DIR / f"{f}.csv").exists()]
if missing_files:
    # Streamlit Cloud only has the files in the repo, so data/ is empty on first start
    with st.spinner("First start: downloading NFL data (about 2 minutes)..."):
        try:
            download_data()
        except Exception as exc:  # noqa: BLE001 - show the reason instead of a stack trace
            st.error(f"Could not download the NFL data automatically:\n\n```\n{exc}\n```")
            st.stop()
    st.cache_data.clear()
    missing_files = [f for f in DATA_FILES if not (DATA_DIR / f"{f}.csv").exists()]
if missing_files or not MODEL_PATH.exists() or load_model_info() is None:
    st.error(
        "Missing or outdated data/model"
        + (f" (missing data: {', '.join(missing_files)})" if missing_files else "")
        + ". From the project root run:\n\n"
        "```\npython src/load_data.py\npython src/train_model.py\n```"
    )
    st.stop()

log("data and model present, building features")
model_info = load_model_info()
panel = get_panel()
log("features built")
weeks_available = projectable_weeks(panel)
next_season, next_week = default_week(panel)
scoring_label = {"ppr": "PPR", "half": "Half-PPR", "std": "Standard"}.get(
    model_info["scoring"], model_info["scoring"])
unit = points_unit(model_info["scoring"])          # axis titles, e.g. "Fantasy points (PPR)"
theme = chart_theme()

autoload_league()


# ---------- Sidebar ----------

with st.sidebar:
    st.header("Week")
    seasons = sorted({s for s, _ in weeks_available}, reverse=True)
    season = st.selectbox("Season", seasons, index=seasons.index(next_season))
    season_weeks = [w for s, w in weeks_available if s == season]
    week = st.selectbox(
        "Week", season_weeks,
        index=season_weeks.index(next_week) if season == next_season else len(season_weeks) - 1,
        format_func=lambda w: f"Week {w}" + (" (upcoming)" if (season, w) == (next_season, next_week)
                                             else ""))

    st.header("Explanations")
    level = st.segmented_control(
        "Explanation level", content.LEVELS, default=content.SIMPLE, key="explain_level",
        help="Simple: plain words, every term defined; no football knowledge needed. "
             "Detailed: the actual stats, windows and methods.") or content.SIMPLE

    st.header("Strategy")
    strategy = st.radio("Lineup strategy", list(STRATEGY_HELP), index=0,
                        captions=list(STRATEGY_HELP.values()), label_visibility="collapsed")

    st.header("Lineup slots")
    synced = st.session_state.get("league")
    use_league_slots = bool(synced and synced.slots) and st.checkbox(
        f"Use {synced.name}'s lineup settings", value=True, key="use_league_slots")
    if use_league_slots:
        slots = list(synced.slots)
        counts = pd.Series([SLOT_LABELS.get(s, s) for s in slots]).value_counts(sort=False)
        st.caption(", ".join(f"{n} {s}" for s, n in counts.items()))
    else:
        slot_counts = {
            "QB": st.number_input("QB", 0, 3, 1),
            "RB": st.number_input("RB", 0, 4, 2),
            "WR": st.number_input("WR", 0, 4, 2),
            "TE": st.number_input("TE", 0, 3, 1),
            "FLEX": st.number_input("FLEX (RB/WR/TE)", 0, 3, 1),
            "SUPER_FLEX": st.number_input("Superflex (QB/RB/WR/TE)", 0, 2, 0),
            "K": st.number_input("K", 0, 2, 1),
            "DST": st.number_input("DST", 0, 2, 1),
        }
        slots = [pos for pos, n in slot_counts.items() for _ in range(n)]

    st.divider()
    if model_info["test_mae"] is not None:
        st.caption(
            f"{scoring_label} scoring. On the {model_info['test_start']}+ test seasons, "
            f"projections for fantasy-relevant players were off by "
            f"{model_info['test_mae']:.1f} points on average (vs "
            f"{model_info['baseline_mae']:.1f} for a 3-game average), and "
            f"{model_info['coverage']:.0%} of scores landed inside the floor-to-ceiling range.")
    if st.button("Refresh injury reports"):
        get_projections.clear()
        get_simulation.clear()

try:
    projections = get_projections(int(season), int(week))
except SystemExit as e:  # predict_week raises this when there are no games that week
    st.warning(str(e))
    st.stop()
sim = get_simulation(int(season), int(week))
has_actual = projections["actual"].notna().any()
by_id = projections.set_index("player_id")

st.title("Film Room")
st.caption(f"{scoring_label} projections for {season} week {week}")

lineup_tab, league_tab, outlook_tab, trades_tab, rankings_tab, how_tab = st.tabs(
    ["My lineup", "League sync", "Outlook", "Trades", "Player rankings", "How it works"])


# ---------- My lineup ----------

labels, player_info = player_options(int(season))
all_ids = list(labels.keys())

# ---------- League sync (its own tab) ----------
# This runs before the My lineup tab's code, even though that tab is shown first: the sync
# fills in the roster and opponent, which must happen before those widgets are drawn.
with league_tab:
    synced = league_panel(int(season), int(week), player_info)
    league_fa = None
    if synced:
        rosters, my_team, opp_team = synced
        league = st.session_state["league"]
        # Fill in the roster and opponent whenever the league, team or week changes.
        # Edits made after that stick until the next change.
        sig = (league.platform, league.league_id, my_team, int(week),
               st.session_state["league_fetched_at"])
        if st.session_state.get("league_applied") != sig:
            st.session_state["roster"] = rosters.get(my_team, [])
            st.session_state["opponent"] = rosters.get(opp_team, []) if opp_team else []
            st.session_state["league_applied"] = sig
        rostered = {p for ids in rosters.values() for p in ids}
        league_fa = [p for p in projections["player_id"] if p not in rostered]
        st.success(f"Your roster ({len(rosters.get(my_team, []))} players) and this week's "
                   "opponent are filled in on the My lineup tab.")

with lineup_tab:
    if synced:
        st.caption(f"Roster synced from {st.session_state['league'].name} (League sync tab). "
                   "Edits here stick until the league, team or week changes.")
    else:
        st.caption("Type your roster below, or connect your league on the League sync tab to "
                   "fill everything in automatically.")
    roster_ids = st.multiselect("Your roster", all_ids, format_func=labels.get,
                                key="roster", placeholder="Start typing a player's name...")

    c1, c2 = st.columns(2)
    with c1.expander("Opponent's roster" + (" (from your league)" if synced else
                                            " (optional): win probability and strategy")):
        opp_ids = st.multiselect(
            "Opponent's players", [p for p in all_ids if p not in roster_ids],
            format_func=labels.get, key="opponent",
            placeholder="Add your opponent's players...")
        st.caption("We assume your opponent starts their highest-projected lineup.")
    with c2.expander("Free agents" + (" (from your league)" if synced else
                                      " (optional): pickup suggestions")):
        use_league_fa = False
        fa_ids, scan_all = [], False
        if league_fa is not None:
            use_league_fa = st.checkbox(
                f"Use free agents from {st.session_state['league'].name} "
                f"({len(league_fa)} players with projections)", value=True, key="use_league_fa")
        if not use_league_fa:
            fa_ids = st.multiselect(
                "Players available in your league",
                [p for p in all_ids if p not in roster_ids and p not in opp_ids],
                format_func=labels.get, key="free_agents",
                placeholder="Add players on your waiver wire...")
            scan_all = st.checkbox("Or scan every player not on either roster", value=not fa_ids,
                                   help="Some of these may already be on other teams in your league.")

    if not roster_ids:
        st.info("Add the players on your roster to get a personalized lineup. "
                "Add your opponent's roster too, to see your chance of winning.")
    else:
        roster = projections[projections["player_id"].isin(roster_ids)]
        missing = player_info.loc[[p for p in roster_ids if p not in by_id.index]]

        # Opponent
        opp_totals, opp_starters = None, None
        if opp_ids:
            opp_roster = projections[projections["player_id"].isin(opp_ids)]
            opp_starters, _ = recommend_lineup(opp_roster, slots)
            opp_totals = sim.totals(starter_ids(opp_starters))

        chosen, candidates = choose_lineup(roster, slots, sim, strategy, opp_totals)
        starters, bench = with_why(chosen["starters"]), with_why(chosen["bench"])
        balanced = candidates[0]

        # ----- Summary -----
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Projected points", f"{chosen['projected']:.1f}")
        m2.metric("Likely range", f"{chosen['p10']:.0f} to {chosen['p90']:.0f}",
                  help="10th to 90th percentile of 10,000 simulated weeks")
        if opp_totals is not None:
            m3.metric("Opponent projected", f"{opp_starters['projected'].sum():.1f}")
            m4.metric("Win probability", pct(chosen["win_prob"]),
                      delta=(f"{(chosen['win_prob'] - balanced['win_prob']) * 100:+.1f}% vs "
                             "max-projection lineup") if chosen is not balanced else None)
        if has_actual:
            (m3 if opp_totals is None else m1).metric(
                "Actual points", f"{starters['actual'].sum():.1f}")

        # ----- Strategy explanation -----
        if opp_totals is not None:
            favored = balanced["win_prob"] >= 0.5
            if strategy == "Auto":
                if chosen is balanced:
                    msg = (f"You're {'favored' if favored else 'the underdog'} "
                           f"({pct(balanced['win_prob'])} win chance). Your highest-projected "
                           "lineup is also your best shot at winning, so no changes needed.")
                else:
                    safer = chosen["p90"] - chosen["p10"] < balanced["p90"] - balanced["p10"]
                    style = "safer" if safer else "higher-upside"
                    if safer and favored:
                        why = ("When you're favored, avoiding a bad week matters more than "
                               "raw points.")
                    elif not safer and not favored:
                        why = ("When you're the underdog, you need a big week, so upside "
                               "matters more than raw points.")
                    else:
                        why = (f"This matchup is close, and in the simulations the {style} "
                               "lineup wins slightly more often.")
                    msg = (f"You're {'favored' if favored else 'the underdog'} "
                           f"({pct(balanced['win_prob'])} win chance with your highest-projected "
                           f"lineup). {why} This {style} lineup raises your chance to "
                           f"**{pct(chosen['win_prob'])}**.")
                st.info(msg)

            with st.expander("Compare lineup strategies"):
                comp = []
                for c in candidates:
                    swapped_in = c["starters"][c["starters"]["player_id"].isin(
                        c["ids"] - balanced["ids"])]["player_display_name"].tolist()
                    names = " / ".join(dict.fromkeys(c["labels"]))
                    comp.append({"Lineup": names + ("  ✓" if c is chosen else ""),
                                 "Projected": c["projected"],
                                 "Range": f"{c['p10']:.0f} to {c['p90']:.0f}",
                                 "Win %": c["win_prob"] * 100,
                                 "Changes vs. Balanced": ", ".join(swapped_in) or "-"})
                st.dataframe(pd.DataFrame(comp), hide_index=True, width="stretch",
                             column_config={"Projected": st.column_config.NumberColumn(format="%.1f"),
                                            "Win %": st.column_config.NumberColumn(format="%.1f%%")})

                # Distribution of the score margin for the chosen lineup
                st.altair_chart(margin_chart(chosen["totals"] - opp_totals, unit, theme),
                                width="stretch")

            with st.expander("Opponent's projected lineup"):
                show_table(with_why(opp_starters), ["slot"] + PLAYER_COLS)
        elif strategy == "Auto":
            st.caption("Tip: add your opponent's roster above to optimize for your chance "
                       "of winning instead of just projected points.")

        # ----- Starters -----
        cols = ["slot"] + PLAYER_COLS + (["actual"] if has_actual else [])
        st.subheader("Start")
        show_table(starters, cols)

        for _, r in starters.iterrows():
            status = r.get("injury_status")
            if isinstance(status, str) and status.startswith("Questionable"):
                st.warning(f"{r['player_display_name']} is questionable. "
                           "Check the final injury report before kickoff.")

        empty = starters[starters["player_display_name"] == "(empty)"]
        if not empty.empty:
            st.error(f"Not enough healthy players to fill: {', '.join(empty['slot'])}. "
                     "See the pickup suggestions below.")

        with st.expander("Why this projection? Pick any player on your roster"):
            explainable = pd.concat([starters.dropna(subset=["player_id"]),
                                     bench.dropna(subset=["player_id"])])
            explainable = explainable[explainable["player_id"].isin(by_id.index)]
            if not explainable.empty:
                pick_id = st.selectbox(
                    "Player", explainable["player_id"].tolist(), key="why_pick",
                    format_func=lambda pid: labels.get(pid, pid))
                why_panel(by_id.loc[pick_id].to_dict() | {"player_id": pick_id}, level, theme)

        # ----- Close calls -----
        score_col = STRATEGIES.get(strategy, "projected")
        calls = close_calls(chosen["starters"], chosen["bench"], score_col)
        if calls:
            st.subheader("Closest calls")
            for s, b, margin in calls:
                st.markdown("- " + compare(s, b, score_col))

        # ----- Bench -----
        st.subheader("Bench")
        bench_rows = bench
        if not missing.empty:
            # Not projected this week: either the team is on bye, or the player hasn't
            # played recently (injured, inactive)
            teams_playing = set(projections["team"])
            on_bye = ~missing["team"].isin(teams_playing)
            bench_rows = pd.concat([bench_rows, pd.DataFrame({
                "player_display_name": missing["player_display_name"],
                "position": missing["position"], "team": missing["team"],
                "injury_status": np.where(on_bye, "Bye week", "Not projected (no recent games)"),
            })], ignore_index=True)
        if bench_rows.empty:
            st.write("Nobody on the bench.")
        else:
            show_table(bench_rows, cols[1:])

        # ----- Range of outcomes chart -----
        st.subheader("Range of outcomes")
        chart_rows = range_rows(chosen["starters"], chosen["bench"], missing)
        ceilings = chart_rows["ceiling"].dropna()
        # extra room on the right for the slot / status label at the end of each bar
        x_dom = _domain(chart_rows["floor"].dropna(), ceilings,
                        pad=0.22 * float(ceilings.max()) if len(ceilings) else 1.0)
        starters_df = chart_rows[chart_rows["group"] == "Starters"]
        bench_df = chart_rows[chart_rows["group"] == "Bench"]
        st.altair_chart(range_chart(starters_df, "Starters, by lineup slot", unit, theme, x_dom),
                        width="stretch")
        if not bench_df.empty:
            st.altair_chart(range_chart(bench_df, f"Bench ({len(bench_df)} player{'s' if len(bench_df) != 1 else ''})", unit,
                                        theme, x_dom, show_legend=False), width="stretch")
        st.caption(
            f"Each bar runs from a player's floor (10th percentile) to ceiling (90th "
            f"percentile); the dark tick is the projection and the ring the median. Both "
            f"charts share one axis. Across 10,000 simulated weeks this lineup scores between "
            f"**{chosen['p10']:.0f}** and **{chosen['p90']:.0f}** points 80% of the time "
            f"(10th to 90th percentile).")

        # ----- Pickups -----
        if use_league_fa or fa_ids or scan_all:
            if use_league_fa:
                pool = projections[projections["player_id"].isin(league_fa)]
            elif fa_ids:
                pool = projections[projections["player_id"].isin(fa_ids)]
            else:
                pool = projections[~projections["player_id"].isin(roster_ids + opp_ids)]
            pickups = suggest_pickups(roster, pool, slots, sim, strategy, opp_totals)
            st.subheader("Pickup suggestions")
            if pickups.empty:
                st.write("No available player would improve your lineup this week.")
            else:
                win_mode = strategy == "Auto" and opp_totals is not None
                if win_mode:
                    pickups["gain"] = pickups["gain"] * 100
                gain_label = {"Safe": "Floor gain", "Upside": "Ceiling gain"}.get(
                    strategy, "Win % gain" if win_mode else "Points gain")
                st.dataframe(
                    for_display(with_why(pickups)).reindex(
                        columns=PLAYER_COLS[:-1] + ["gain", "replaces"]),
                    column_config=COL_CONFIG | {
                        "gain": st.column_config.NumberColumn(
                            gain_label, format="+%.1f%%" if win_mode else "+%.1f"),
                        "replaces": "Would start over"},
                    hide_index=True, width="stretch")
                if use_league_fa:
                    st.caption("Only players not on any team in your league.")
                elif not fa_ids:
                    st.caption("Scanned all players not on your or your opponent's roster. "
                               "Sync your league or add its free agents for accurate suggestions.")


# ---------- Outlook ----------

HORIZON_NAMES = {1: "This week", 2: "1 week later", 3: "2 weeks later", 4: "3 weeks later"}


def outlook_table(ol, weeks, status=None):
    """Players x weeks: "@ ATL · 18.2 E" cells, colored by matchup difficulty.
    status: {player_id: injury status this week} shown in its own column."""
    labels, cells, kinds = {}, {}, {}
    for pid, g in ol.groupby("player_id", sort=False):
        first = g.iloc[0]
        lab = player_label(first["player_display_name"], first["position"], first["team"])
        labels[pid] = lab
        for _, r in g.iterrows():
            col = f"Wk {int(r['week'])}"
            if r["is_bye"]:
                cells[(lab, col)], kinds[(lab, col)] = "BYE", "Bye"
            else:
                letter = MATCHUP_LETTER.get(r["matchup"], "")
                cells[(lab, col)] = (f"{opp_label(r['opponent_team'], r['is_home'])} · "
                                     f"{r['projected']:.1f}" + (f" {letter}" if letter else ""))
                kinds[(lab, col)] = r["matchup"]
    week_cols = [f"Wk {w}" for w in weeks]
    text = pd.Series(cells).unstack().reindex(index=list(labels.values()), columns=week_cols)
    kind = pd.Series(kinds).unstack().reindex(index=text.index, columns=week_cols)

    totals = ol[~ol["is_bye"]].groupby("player_id")["projected"].sum()
    sched = schedule_summary(ol)
    text["Total"] = [f"{totals.get(pid, 0):.1f}" for pid in labels]
    text["Schedule"] = [
        f"{sched.loc[pid, 'schedule']} (avg opp. rank {sched.loc[pid, 'avg_rank']:.0f})"
        if pid in sched.index else "-" for pid in labels]
    kind["Total"] = None
    kind["Schedule"] = [sched.loc[pid, "schedule"] if pid in sched.index else None
                        for pid in labels]
    if status:
        text.insert(0, "Status now", [status.get(pid, "") for pid in labels])
        kind.insert(0, "Status now", None)

    def css(k):
        if k in MATCHUP_FILL:
            return f"background-color: {MATCHUP_FILL[k]}; color: {MATCHUP_TEXT}"
        if k == "Bye":
            return "font-weight: 600; font-style: italic"
        return ""

    return text.style.apply(lambda _: kind.map(css), axis=None)


with outlook_tab:
    hb = model_info.get("horizon")
    if not roster_ids:
        st.info("Add your roster on the My lineup tab (or sync your league) to see the next "
                "few weeks for each of your players.")
    else:
        top = st.columns([2, 3])
        n_weeks = top[0].select_slider("Weeks to show", options=[2, 3, 4], value=4,
                                       key="outlook_weeks")
        ol_all = get_outlook(int(season), int(week))
        ol = ol_all[ol_all["player_id"].isin(roster_ids) & (ol_all["horizon"] <= n_weeks)]
        weeks = sorted(ol["week"].unique())
        no_rows = [labels.get(p, p) for p in roster_ids if p not in set(ol["player_id"])]

        if ol.empty:
            st.warning("None of your players can be projected from this week.")
        else:
            span = f"weeks {weeks[0]}-{weeks[-1]}" if len(weeks) > 1 else f"week {weeks[0]}"
            st.subheader(f"Your roster, {span}")
            # order players by total projection over the span
            order = (ol[~ol["is_bye"]].groupby("player_id")["projected"].sum()
                     .reindex(ol["player_id"].unique()).fillna(0).sort_values(ascending=False))
            ol = ol.set_index("player_id").loc[order.index].reset_index()
            status_now = {pid: s for pid, s in projections.set_index("player_id")["injury_status"]
                          .items() if isinstance(s, str) and s}
            st.dataframe(outlook_table(ol, weeks, status_now), width="stretch")
            st.caption(
                "Each cell: opponent ('vs' home, '@' away) · projected points. Matchup "
                "difficulty comes from how many points the opponent has allowed to the "
                f"player's position over its last 5 games, ranked among all defenses as of "
                f"week {week}: **E** (blue) = easy, top third; **T** (red) = tough, bottom "
                "third; no letter = middle third. Schedule = the average over the shown weeks. "
                "Projections assume the player plays; 'Status now' is this week's injury report.")
            if no_rows:
                st.caption("Not shown (no recent games to project from): " + ", ".join(no_rows))

            # ----- How much to trust later weeks (measured) -----
            if hb and hb.get("rows"):
                rows = [r for r in hb["rows"] if r["horizon"] <= n_weeks]
                first = rows[0]
                last = rows[-1]
                acc = pd.DataFrame([{
                    "Projected week": HORIZON_NAMES.get(r["horizon"], f"+{r['horizon'] - 1} weeks"),
                    "Avg error (pts)": r["mae"],
                    "3-game avg error (pts)": r["baseline_mae"],
                    "Model range hit rate": r["coverage_model"] * 100,
                    "Range widened by": r["scale"],
                    "Shown range hit rate": r["coverage_shown"] * 100,
                    "Player-weeks tested": r["n"],
                } for r in rows])
                with st.container(border=True):
                    st.markdown("**How accurate are later weeks?** Measured, not assumed:")
                    a, b = st.columns([3, 2])
                    a.dataframe(acc, hide_index=True, width="stretch", column_config={
                        "Avg error (pts)": st.column_config.NumberColumn(format="%.2f"),
                        "3-game avg error (pts)": st.column_config.NumberColumn(format="%.2f"),
                        "Model range hit rate": st.column_config.NumberColumn(format="%.1f%%"),
                        "Range widened by": st.column_config.NumberColumn(format="×%.2f"),
                        "Shown range hit rate": st.column_config.NumberColumn(format="%.1f%%"),
                    })
                    drop = (last["mae"] / first["mae"] - 1) * 100
                    seasons_txt = ", ".join(str(s) for s in hb["test_seasons"])
                    b.markdown(
                        f"In a backtest over {seasons_txt} (projecting from every week "
                        f"{hb['anchor_weeks'][0]}-{hb['anchor_weeks'][1]} with models that never "
                        f"saw those seasons), projections {last['horizon'] - 1} weeks further out "
                        f"missed by **{last['mae']:.2f}** points on average, versus "
                        f"**{first['mae']:.2f}** for this week ({drop:+.0f}%).\n\n"
                        "Later weeks are less certain because the model can only use what is "
                        "known today: Vegas lines and injury reports aren't out yet, and form, "
                        "roles and opponents' defenses keep changing.\n\n"
                        f"To keep later ranges honest they are widened by a factor measured on "
                        f"the {hb['calibration_season']} season, chosen so they contain the real "
                        f"score as often as this week's ranges do "
                        f"({hb['calibration_target']:.0%} in {hb['calibration_season']}).")

            # ----- Charts -----
            st.subheader("Projection by week")
            chart_ids = st.multiselect(
                "Players to chart", list(order.index), default=list(order.index[:6]),
                format_func=lambda p: labels.get(p, p), key="outlook_chart_players")
            if chart_ids:
                sub = ol[ol["player_id"].isin(chart_ids)]
                y_dom = _domain(sub["floor"].dropna(), sub["ceiling"].dropna())
                for i in range(0, len(chart_ids), 2):
                    row = st.columns(2)
                    for col, pid in zip(row, chart_ids[i:i + 2]):
                        g = sub[sub["player_id"] == pid]
                        first_row = g.iloc[0]
                        is_dst = first_row["position"] == "DST"
                        title = (f"{team_name(first_row['team'])} D/ST" if is_dst
                                 else first_row["player_display_name"])
                        total = g.loc[~g["is_bye"], "projected"].sum()
                        subtitle = (f"{first_row['position']} · {team_name(first_row['team'])} · "
                                    f"{total:.0f} projected pts over {len(weeks)} weeks")
                        with col:
                            st.altair_chart(outlook_chart(g, title, unit, theme, y_dom, weeks,
                                                          subtitle), width="stretch")
                st.caption("Each chart is one player. Numbers on the dots are the projected "
                           "points; under each week is the opponent ('vs' home, '@' away). Shaded "
                           "band: floor (10th percentile) to ceiling (90th percentile), widened for "
                           "later weeks as measured above. All charts share one y-axis."
                           + (" Diamonds: actual points." if ol["actual"].notna().any() else ""))


# ---------- Trades ----------

ESTIMATE_NOTE = ("All numbers here are estimates from the projection model: each player's "
                 "weeks are simulated from their floor, median and ceiling, treating players "
                 "and weeks as independent. Ranges are 80% ranges (10th to 90th percentile). "
                 "Nothing here predicts whether the other manager would accept a trade.")


def plabel(pid):
    return labels.get(pid, pid)


with trades_tab:
    if not roster_ids:
        st.info("Add your roster on the My lineup tab (or sync your league) to value your "
                "players and analyze trades.")
    else:
        weekly_all = get_ros_weekly(int(season), int(week))
        all_weeks = sorted(weekly_all["week"].unique())
        c1, c2 = st.columns(2)
        end_week = c1.select_slider(
            "Count weeks through", options=all_weeks, value=min(17, all_weeks[-1]),
            key="trade_end_week",
            help="Stop before your fantasy playoffs, or include them. Week 18 is the last "
                 "NFL regular-season week.")
        ir_choice = c2.selectbox(
            "Players on injured reserve", ["Out for the rest of the span", "Back after 4 weeks"],
            key="trade_ir", help="Return dates aren't known. The NFL minimum IR stay is 4 games.")
        ir_after = None if ir_choice.startswith("Out") else 4
        tm = get_trade_model(int(season), int(week), int(end_week), ir_after)
        table, ros_all = tm["table"], tm["ros"]
        span_weeks = sorted(table["week"].unique())
        span = f"weeks {span_weeks[0]}-{span_weeks[-1]}" if len(span_weeks) > 1 else f"week {span_weeks[0]}"
        status_all = get_status(int(season), int(week))
        st.caption(ESTIMATE_NOTE)

        # ----- 1. ROS value -----
        st.subheader("1. Rest-of-season value: your roster")
        mine = ros_all[ros_all["player_id"].isin(roster_ids)].copy()
        missing_ros = [plabel(p) for p in roster_ids if p not in set(mine["player_id"])]
        mine["label"] = [plabel(p) for p in mine["player_id"]]
        mine["status"] = [status_all.get(p, "") or "Healthy" for p in mine["player_id"]]
        mine["range"] = [f"{lo:.0f} to {hi:.0f}" for lo, hi in zip(mine["ros_floor"], mine["ros_ceiling"])]
        mine["byes"] = [", ".join(map(str, b)) or "-" for b in mine["bye_weeks"]]
        st.dataframe(
            mine[["label", "ros", "range", "ros_unweighted", "games", "per_game", "byes", "status"]],
            hide_index=True, width="stretch", column_config={
                "label": "Player",
                "ros": st.column_config.NumberColumn("ROS value (est.)", format="%.1f",
                                                     help="Accuracy-weighted projected points"),
                "range": st.column_config.TextColumn("80% range"),
                "ros_unweighted": st.column_config.NumberColumn("Unweighted total", format="%.1f"),
                "games": st.column_config.NumberColumn("Games counted"),
                "per_game": st.column_config.NumberColumn("Per game", format="%.1f"),
                "byes": "Bye week", "status": "Status now"})
        if not mine.empty:
            st.altair_chart(ros_chart(mine, unit, theme, span), width="stretch")
        w_text = ", ".join(f"week {span_weeks[0] + h - 1}: ×{w:.2f}"
                           for h, w in sorted(tm["weights"].items()) if span_weeks[0] + h - 1 <= span_weeks[-1])
        st.caption(
            f"ROS value adds up each player's projected points for {span}, counting 0 for byes "
            "and weeks they're expected to miss. Later weeks are less certain, so they count a "
            f"little less ({w_text}): each week's weight is this week's measured average error "
            "divided by that week's (from the multi-week backtest), never rising with distance. "
            "Weeks beyond the measured range extend the trend. The unweighted total is shown too."
            + (f" Not valued (no projections): {', '.join(missing_ros)}." if missing_ros else ""))

        # ----- 2. Trade analyzer -----
        st.subheader("2. Trade analyzer")
        league = st.session_state.get("league")
        lr = st.session_state.get("league_rosters")
        my_team = st.session_state.get("league_team")
        league_mode = bool(league is not None and lr and my_team)
        rosters_by_name, upcoming = {}, None
        if league_mode:
            team_names = {t.team_id: t.name for t in league.teams}
            for tid, ids in lr[1].items():
                if tid != my_team:
                    rosters_by_name[team_names[tid]] = tuple(ids)
            opp_tid = league.opponent_id(my_team, int(week))
            upcoming = team_names.get(opp_tid)
            partner_name = st.selectbox("Trade partner", ["(not sure yet)"] + sorted(rosters_by_name),
                                        key="trade_partner")
            partner_ids = rosters_by_name.get(partner_name)
        else:
            with st.expander("Trade partner's roster (optional: lets the app re-optimize their "
                             "lineup too)"):
                partner_name = st.text_input("Their team name", value="Trade partner",
                                             key="trade_partner_name") or "Trade partner"
                partner_ids = tuple(st.multiselect(
                    "Their players", [p for p in all_ids if p not in roster_ids],
                    format_func=plabel, key="trade_partner_ids")) or None
                if st.checkbox("They're my opponent this week", key="trade_partner_is_opp"):
                    upcoming = partner_name
            if partner_ids:
                rosters_by_name = {partner_name: partner_ids}
        partner = trades.Roster(partner_name, partner_ids) if partner_ids else None
        if partner is not None and partner_name == upcoming:
            st.warning(f"{partner_name} is your opponent this week: any player you send them "
                       f"could play against you in week {week}.")

        c1, c2 = st.columns(2)
        give = c1.multiselect("You give", roster_ids, format_func=plabel, key="trade_give")
        get_options = (list(partner.player_ids) if partner is not None else
                       [p for p in ros_all["player_id"] if p not in set(roster_ids)])
        get = c2.multiselect("You get", get_options, format_func=plabel, key="trade_get",
                             placeholder="Players you'd receive...")
        if give or get:
            ev = trades.LineupEvaluator(table, slots)
            res = trades.analyze_trade(trades.Roster("You", tuple(roster_ids)), give, get, table,
                                       slots, tm["draws"], partner=partner, status=status_all,
                                       evaluator=ev, premiums=tm["premiums"])
            me, them, vd = res["me"], res["them"], res["verdict"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Your lineup (est.)", f"{me['per_week']:+.1f} pts/week",
                      help=f"80% range {me['per_week_low']:+.1f} to {me['per_week_high']:+.1f}")
            m1.caption(f"80% range {me['per_week_low']:+.1f} to {me['per_week_high']:+.1f} per week")
            m2.metric(("Their side (rough est.)" if them["approximate"] else "Their lineup (est.)"),
                      f"{them['per_week']:+.1f} pts/week")
            m2.caption(("Their roster is unknown, so this is the raw value of the players "
                        "exchanged, not their lineup." if them["approximate"] else
                        f"80% range {them['per_week_low']:+.1f} to {them['per_week_high']:+.1f} per week"))
            m3.metric("Verdict (estimate)", vd["label"])
            m3.caption(f"You come out ahead of them in {vd['p_you_ahead']:.0%} of simulated "
                       "seasons, after the market premium below. 'Favors you' means more than "
                       "60%, 'favors them' less than 40%; in between is 'roughly even'.")
            prem = res["premium"]
            ranks = ros_all.set_index("player_id")["pos_rank"]
            pos_of = ros_all.set_index("player_id")["position"]
            n_wk = len(span_weeks)
            bits = [f"you pay a premium of {v:.1f} pts ({v / n_wk:.1f}/week) for {plabel(pid)} "
                    f"(#{ranks.get(pid, 0)} {pos_of.get(pid, '')})" for pid, v in prem["get"].items()]
            bits += [f"you're credited {v:.1f} pts ({v / n_wk:.1f}/week) for sending {plabel(pid)} "
                     f"(#{ranks.get(pid, 0)} {pos_of.get(pid, '')})" for pid, v in prem["give"].items()]
            if bits:
                st.markdown("**Market premium:** " + "; ".join(bits) + ". Top players at the most "
                            "valuable positions cost more than their projected points, so the "
                            "verdict counts this.")
            st.altair_chart(trade_week_chart(me["weekly"], unit, theme), width="stretch")
            changes = me["slots"].dropna()
            moved = changes[changes["change"].abs() >= 0.05]
            if not moved.empty:
                st.markdown("**Slot by slot (your lineup, average per week):** "
                            + "; ".join(f"{c:+.1f} pts/week at {slot}"
                                        for slot, c in moved["change"].items()))
            with st.expander("Weekly breakdown"):
                wk = me["weekly"].reset_index().rename(columns={"index": "week"})
                st.dataframe(wk, hide_index=True, width="stretch", column_config={
                    "week": "Week",
                    "before": st.column_config.NumberColumn("Best lineup before", format="%.1f"),
                    "after": st.column_config.NumberColumn("Best lineup after", format="%.1f"),
                    "change": st.column_config.NumberColumn("Change", format="%+.1f")})
            for w_ in res["warnings"]:
                st.warning(w_)
            st.caption("Both lineups are re-optimized every week with and without the trade, so "
                       "byes, bench depth and empty slots count, not just the players' totals. "
                       + ESTIMATE_NOTE)

        # ----- 3. Roster holes and trade finder -----
        st.subheader("3. Roster holes and trade finder")
        if league_mode:
            candidates = sorted({p for ids in rosters_by_name.values() for p in ids})
            cand_note = "Targets come from the other rosters in your league."
        else:
            candidates = [p for p in ros_all["player_id"] if p not in set(roster_ids)]
            cand_note = ("Your league isn't synced, so targets can be anyone not on your roster "
                         "(they may be free agents or on any team)"
                         + (f"; players on {partner_name}'s pasted roster are marked." if partner else "."))
        found = find_trades(int(season), int(week), int(end_week), ir_after, tuple(slots),
                            tuple(roster_ids), tuple(rosters_by_name.items()), tuple(candidates),
                            upcoming)
        holes = found["holes"][found["holes"]["gap"] > 0.05]
        if holes.empty:
            st.success("No slot has a realistic upgrade within what your bench could buy.")
        else:
            st.markdown("**Your weakest lineup slots** (estimated points per week you could "
                        "gain with the best realistic alternative):")
            st.dataframe(holes[["slot_label", "starter", "current", "best_alternative",
                                "alternative", "gap"]],
                         hide_index=True, width="stretch", column_config={
                             "slot_label": "Slot", "starter": "Usual starter",
                             "current": st.column_config.NumberColumn("Now (pts/wk)", format="%.1f"),
                             "best_alternative": "Best realistic alternative",
                             "alternative": st.column_config.NumberColumn("Them (pts/wk)", format="%.1f"),
                             "gap": st.column_config.NumberColumn("Gap", format="+%.1f")})
            st.caption(f"'Realistic' = a player whose trade price per week (ROS value plus the "
                       f"positional premium for top RBs, WRs and so on) is within what your surplus "
                       f"could buy: about {found['capacity']:.1f} pts/week (110% of your best surplus "
                       "player's price plus half of your second-best). Gaps are in projected "
                       "points. " + cand_note)

        targets = found["targets"]
        if not targets.empty:
            st.markdown("**Trade targets**, ranked by how much they'd add to your lineup:")
            show = targets.head(12).copy()
            show["player"] = [plabel(p) for p in show["player_id"]]
            show["flags"] = [" · ".join(x for x in [
                "Your opponent this week" if r["owner_is_opponent"] else "",
                r["hint"], "Teammate injuries" if r["role"] else ""] if x) for _, r in show.iterrows()]
            n_wk = len(span_weeks)
            show["price_wk"] = show["price"] / n_wk
            show["premium_wk"] = show["premium"] / n_wk
            cols = ["player", "marginal_per_week", "price_wk", "premium_wk", "status", "next4",
                    "flags"] + (["owner"] if show["owner"].notna().any() else [])
            st.dataframe(show[cols], hide_index=True, width="stretch", column_config={
                "player": "Player",
                "marginal_per_week": st.column_config.NumberColumn(
                    "Adds to your lineup (est. pts/wk)", format="+%.1f"),
                "price_wk": st.column_config.NumberColumn(
                    "Trade price (pts/wk)", format="%.1f",
                    help="ROS value per week plus the positional premium"),
                "premium_wk": st.column_config.NumberColumn(
                    "Premium (pts/wk)", format="%.1f",
                    help="Extra cost for top players at valuable positions"),
                "status": "Status now", "next4": "Next 4 weeks' matchups",
                "flags": "Notes", "owner": "Owner"})
            notes = [f"**{plabel(r['player_id'])}**: {r['role']}" for _, r in show.iterrows() if r["role"]]
            notes += [f"**{plabel(r['player_id'])}** ({r['hint']}): {r['hint_text']}"
                      for _, r in show.iterrows() if r["hint_text"]]
            if notes:
                with st.expander("Details on these targets"):
                    st.markdown("\n".join(f"- {n}" for n in notes))

        pk = found["packages"]
        st.markdown("**Possible packages** (built from any of your players, starting with "
                    "those worth more to other managers than to your lineup):")
        if pk.empty:
            st.write("No 1-for-1 or 2-for-1 package improves your lineup.")
        else:
            view = pk.head(10).copy()
            view["both"] = view["both_improve"].map({True: "Yes", False: "No"}).fillna("Unknown")
            view["you"] = [f"{c:+.1f} ({lo:+.1f} to {hi:+.1f})" for c, (lo, hi) in
                           zip(view["your_change_per_week"], view["your_range"])]
            view["them"] = [f"{c:+.1f}" + (" (rough)" if e == "approximate" else "")
                            for c, e in zip(view["their_change_per_week"], view["their_estimate"])]
            view["opp"] = view["owner_is_opponent"].map({True: "Opponent this week", False: ""})
            view["market"] = [("Yes" if f else f"No ({b:+.1f}/wk)")
                              for f, b in zip(view["fair_price"], view["market_balance_per_week"])]
            view["starter_note"] = [f"Sends starter: {x}" if x else "" for x in view["sends_starter"]]
            st.dataframe(view[["give", "get", "type", "you", "them", "both", "market", "why",
                               "verdict", "starter_note", "opp"]],
                         hide_index=True, width="stretch", column_config={
                             "give": "You give", "get": "You get", "type": "Type",
                             "why": st.column_config.TextColumn(
                                 "Why this package",
                                 help="Fit with the other team: positions they need (starting "
                                      "slots below the league average) and positions they're "
                                      "deep at, plus whether you pay the market price"),
                             "starter_note": " ",
                             "you": "Your lineup, pts/wk (80% range)",
                             "them": "Their side, pts/wk", "both": "Both lineups improve?",
                             "market": st.column_config.TextColumn(
                                 "Fair price?",
                                 help="Yes when the trade price you send (ROS value + "
                                      "positional premium) is at least the target's price and "
                                      "no more than 25% above it; otherwise the difference per "
                                      "week (+ = you overpay)"),
                             "verdict": "Verdict (est.)", "opp": " "})
            st.caption("Ranking: packages where both lineups improve come first, then ones at a "
                       "fair market price (at least the target's trade price, overpaying by no "
                       "more than 25%; top RBs and WRs cost the most), then ones "
                       "that fit the other team: sending players at positions they need and "
                       "taking from positions they're deep at (only when their roster is known). "
                       "Packages can include your starters when your depth covers them; your "
                       "lineup change already accounts for the replacement. 'Unknown' means the "
                       "owner's roster isn't known, so their side is a rough estimate from the "
                       "players' raw value. Only packages adding at least "
                       f"{trades.MIN_PACKAGE_GAIN:g} pts/week to your lineup are shown. "
                       + ESTIMATE_NOTE)

        sur = found["surplus"]
        offer = sur[sur["is_surplus"]] if len(sur) else sur
        if len(offer):
            st.markdown("**Your bench surplus** (valuable players your lineup rarely needs):")
            st.dataframe(offer.assign(player=[plabel(p) for p in offer["player_id"]])[
                ["player", "ros", "marginal", "start_share"]], hide_index=True, width="stretch",
                column_config={
                    "player": "Player",
                    "ros": st.column_config.NumberColumn("ROS value (est.)", format="%.1f"),
                    "marginal": st.column_config.NumberColumn(
                        "Your lineup loses without them", format="%.1f"),
                    "start_share": st.column_config.NumberColumn("Weeks starting", format="percent")})

        my_hints = [(p, found["hints"][p]) for p in roster_ids if p in found["hints"]]
        if my_hints:
            with st.expander("Buy low / sell high hints for your roster"):
                st.markdown("\n".join(f"- **{plabel(p)}: {h[0]}** {h[1]}" for p, h in my_hints))


# ---------- Player rankings ----------

with rankings_tab:
    f1, f2, f3, f4 = st.columns([1, 1, 2, 1])
    pos = f1.selectbox("Position", ["All"] + POSITIONS + ["FLEX"])
    risk_filter = f2.selectbox("Risk", ["Any", "Steady", "Moderate", "Boom/bust"])
    search = f3.text_input("Search player")
    show_injured = f4.checkbox("Show injured players")

    view = projections
    if pos == "FLEX":
        view = view[view["position"].isin(FLEX_POSITIONS)]
    elif pos != "All":
        view = view[view["position"] == pos]
    if risk_filter != "Any":
        view = view[view["risk"] == risk_filter]
    if search:
        view = view[view["player_display_name"].str.contains(search, case=False, regex=False)]
    if not show_injured:
        view = view[view["available"]]

    view = with_why(view.reset_index(drop=True))
    view.insert(0, "rank", view.index + 1)
    rank_cols = ["rank"] + PLAYER_COLS + (["actual"] if has_actual else [])
    st.dataframe(for_display(view).reindex(columns=rank_cols),
                 column_config=COL_CONFIG | {"rank": "#"},
                 hide_index=True, width="stretch", height=500)

    st.subheader("Explain a player")
    pick = st.selectbox("Player", view["player_id"].tolist(), index=None,
                        format_func=lambda pid: by_id.loc[pid, "player_display_name"],
                        placeholder="Choose a player to see why they're projected this way")
    if pick:
        why_panel(by_id.loc[pick].to_dict() | {"player_id": pick}, level, theme)


# ---------- How it works ----------

POSITION_TITLES = {p: f"{content.pos_word(p, plural=True).capitalize()} ({p})" for p in POSITIONS}

with how_tab:
    ev = model_info.get("evaluation")
    hb = model_info.get("horizon") or {}
    st.caption(f"Showing the **{level}** explanation. Switch with *Explanations* in the sidebar.")
    if not ev:
        st.warning("This model was trained before evaluation results were saved. Re-run "
                   "`python src/train_model.py` to fill in the measured numbers on this page.")

    st.header("What the app does")
    st.markdown(content.WHAT_THE_APP_DOES[level])
    st.subheader("Words used in this app" if level == content.SIMPLE else "Terms")
    st.markdown("\n".join(f"- **{term}**: {text}" for term, text in content.GLOSSARY[level]))

    st.header("Where the data comes from")
    st.markdown(content.DATA_SOURCES[level])

    if hb.get("rows"):
        h_first, h_last = hb["rows"][0], hb["rows"][-1]
        horizon_line = (
            f"In testing, projections {h_last['horizon'] - 1} weeks ahead missed by "
            f"{h_last['mae']:.1f} points on average, versus {h_first['mae']:.1f} for this week."
            if level == content.SIMPLE else
            f"Horizon backtest ({', '.join(map(str, hb['test_seasons']))}): MAE "
            f"{h_first['mae']:.2f} at week +0 to {h_last['mae']:.2f} at week +{h_last['horizon'] - 1}; "
            f"ranges widened up to ×{max(r['scale'] for r in hb['rows']):.2f} "
            f"(fitted on {hb['calibration_season']}).")
    else:
        horizon_line = ""
    st.subheader("How the app makes its picks" if level == content.SIMPLE else "Methods")
    st.markdown(content.METHOD_NOTES[level].format(horizon=horizon_line))

    # ----- The 12 factors -----
    st.header("The 12 factors behind every projection")
    st.markdown(
        "Every projection is built from 12 groups of information (\"factors\"). For each one: "
        "what it means, an example, the data behind it, which way it usually pushes the "
        "projection (measured), and how much it moves projections on average for each position."
        if level == content.SIMPLE else
        "Feature groups used by every per-position model, with measured direction and mean "
        "absolute contribution by position (test seasons).")
    impact = (ev or {}).get("factor_impact", {})
    direction = (ev or {}).get("factor_direction", {})
    for group in FACTOR_GROUPS:
        info = content.FACTORS[group]
        with st.expander(f"**{group}**: {info[level].split('. ')[0].rstrip('.')}"):
            st.markdown(f"{info[level]}\n\n**Example:** {info['example']}\n\n"
                        f"**Data used:** {info['data']}")
            by_pos = {p: direction[p][group] for p in POSITIONS
                      if p in direction and group in direction[p]}
            st.markdown("**Typical direction:** " + content.direction_text(group, by_pos, level))
            if impact:
                vals = " · ".join(f"{p} {impact[p].get(group, 0):.2f}" for p in POSITIONS if p in impact)
                st.markdown("**Measured impact** (average points it moves a projection, by "
                            f"position): {vals}")
    if direction:
        st.caption(content.DIRECTION_CAVEAT[level])

    # ----- What impacts each position group -----
    st.header("What impacts each position group the most")
    if impact:
        x_max = float(np.ceil(max(max(v.values()) for v in impact.values()) * 2) / 2 + 0.5)
        grid = st.columns(2)
        for i, p in enumerate(pos for pos in POSITIONS if pos in impact):
            with grid[i % 2]:
                st.altair_chart(factor_impact_chart(impact[p], POSITION_TITLES[p], theme, x_max),
                                width="stretch")
                st.markdown(content.top_factors_sentence(p, impact[p], level))
        st.caption(f"Average of the absolute effect (up or down) across "
                   f"{', '.join(f'{n:,} {p}' for p, n in ev['factor_sample'].items())} test-season "
                   "player-games. All charts share one axis.")
    else:
        st.info("Retrain the model to measure factor impact.")

    # ----- Accuracy -----
    st.header("How accurate are the projections")
    if ev:
        st.markdown(content.accuracy_text(ev, level, scoring_label))
        order = [p for p in POSITIONS if p in ev["error_by_position"]] + ["ALL"]
        labels_acc = {**POSITION_TITLES, "ALL": "All positions"}
        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(error_chart(ev["error_by_position"], order, labels_acc, unit, theme),
                            width="stretch")
        with c2:
            st.altair_chart(hit_rate_chart(ev["range_by_position"], order, labels_acc, theme),
                            width="stretch")
        worst = min((p for p in order if p != "ALL"), key=lambda p: ev["range_by_position"][p]["inside"])
        w = ev["range_by_position"][worst]
        st.caption(
            (f"The dashed line is the 80% target. {POSITION_TITLES[worst]} land inside the range "
             f"least often ({w['inside']:.0%}): their real scores fall below the floor "
             f"{w['below_floor']:.0%} of the time, so treat their floors with extra caution.")
            if level == content.SIMPLE else
            (f"Dashed line: nominal 80% coverage. Lowest coverage: {worst} {w['inside']:.1%} "
             f"(below floor {w['below_floor']:.1%}, above ceiling {w['above_ceiling']:.1%})."))

    # ----- Limitations -----
    st.header("Limitations")
    st.markdown("\n".join(f"- **{t}**: {d}" for t, d in content.LIMITATIONS[level]))
