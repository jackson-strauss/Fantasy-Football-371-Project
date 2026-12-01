"""Sync a fantasy league from Sleeper, ESPN or Yahoo.

Each platform is converted to the same League object: teams with their rosters,
weekly matchups, lineup slots and reception scoring. Platform player ids are
mapped to the GSIS ids the models use via the nflverse/DynastyProcess id table
(nflreadpy.load_ff_playerids), with a name + position fallback. Team defenses
become "DST_<team>".

    Sleeper: public API, league id (or username to list leagues).
    ESPN:    league id; private leagues also need the espn_s2 and SWID cookies.
    Yahoo:   OAuth. You need a Yahoo developer app (client id + secret) and to
             approve access once; the token is refreshed automatically.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

from display import norm_team
from lineup import normalize

DATA = Path("data")
TIMEOUT = 20
HEADERS = {"User-Agent": "fantasy-football-assistant (student project)"}

SLOT_ORDER = ["QB", "RB", "WR", "TE", "REC_FLEX", "WRRB_FLEX", "FLEX", "SUPER_FLEX", "K", "DST"]


class LeagueSyncError(Exception):
    """A problem the user can fix (wrong id, private league, expired login...)."""


@dataclass
class LeagueTeam:
    team_id: str
    name: str
    owner: str
    # dicts: platform_id, name, position, team (as given by the platform)
    players: list = field(default_factory=list)


@dataclass
class League:
    platform: str
    league_id: str
    name: str
    season: int
    current_week: int
    slots: list                      # lineup slots in the app's names (QB, FLEX, DST, ...)
    unsupported_slots: list          # e.g. IDP slots the models don't cover
    rec_points: float | None         # points per reception
    teams: list
    matchups: dict = field(default_factory=dict)   # week -> {team_id: opponent team_id}

    def scoring_name(self):
        return {1.0: "ppr", 0.5: "half", 0.0: "std"}.get(self.rec_points, "custom")

    def team(self, team_id):
        return next(t for t in self.teams if t.team_id == str(team_id))

    def opponent_id(self, team_id, week):
        return self.matchups.get(week, {}).get(str(team_id))


def _get(url, **kw):
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kw)
    except requests.RequestException as e:
        raise LeagueSyncError(f"Couldn't reach {url.split('/')[2]}: {e}") from e
    return r


def _team(abbr):
    """Platform team abbreviation -> the code the models use (LAR -> LA, WSH -> WAS...)."""
    return norm_team(abbr) or str(abbr).upper()


def _ordered(slots):
    return sorted(slots, key=lambda s: SLOT_ORDER.index(s) if s in SLOT_ORDER else 99)


def _pair(pairs):
    """[(team_a, team_b), ...] -> {a: b, b: a}"""
    out = {}
    for a, b in pairs:
        if a is not None and b is not None:
            out[str(a)], out[str(b)] = str(b), str(a)
    return out


# ---------------------------------------------------------------------------
# Sleeper  (https://docs.sleeper.com)
# ---------------------------------------------------------------------------
SLEEPER = "https://api.sleeper.app/v1"
SLEEPER_SLOTS = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "K": "K", "DEF": "DST",
                 "FLEX": "FLEX", "SUPER_FLEX": "SUPER_FLEX", "REC_FLEX": "REC_FLEX",
                 "WRRB_FLEX": "WRRB_FLEX"}
SLEEPER_IGNORE = {"BN", "IR", "TAXI"}


def _sleeper(path):
    r = _get(f"{SLEEPER}{path}")
    if r.status_code != 200:
        raise LeagueSyncError(f"Sleeper returned {r.status_code} for {path}.")
    return r.json()


def sleeper_user_leagues(username, season):
    """[(league_id, name)] for a Sleeper username."""
    user = _sleeper(f"/user/{username.strip()}")
    if not user:
        raise LeagueSyncError(f"No Sleeper user named '{username}'.")
    leagues = _sleeper(f"/user/{user['user_id']}/leagues/nfl/{season}") or []
    return [(lg["league_id"], lg["name"]) for lg in leagues]


def fetch_sleeper(league_id):
    league_id = str(league_id).strip()
    lg = _sleeper(f"/league/{league_id}")
    if not lg:
        raise LeagueSyncError(f"No Sleeper league with id {league_id}.")
    users = {u["user_id"]: u for u in (_sleeper(f"/league/{league_id}/users") or [])}
    rosters = _sleeper(f"/league/{league_id}/rosters") or []
    state = _sleeper("/state/nfl")

    positions = [p for p in lg.get("roster_positions", []) if p not in SLEEPER_IGNORE]
    slots = _ordered([SLEEPER_SLOTS[p] for p in positions if p in SLEEPER_SLOTS])
    teams = []
    for r in rosters:
        u = users.get(r.get("owner_id"), {})
        owner = u.get("display_name") or "Unclaimed team"
        name = (u.get("metadata") or {}).get("team_name") or owner
        players = []
        for pid in r.get("players") or []:
            if not str(pid).isdigit():               # team defenses are team abbreviations
                players.append({"platform_id": f"DST_{_team(pid)}", "name": f"{_team(pid)} DST",
                                "position": "DST", "team": _team(pid)})
            else:
                players.append({"platform_id": str(pid), "name": None, "position": None,
                                "team": None})
        teams.append(LeagueTeam(str(r["roster_id"]), name, owner, players))

    season = int(lg.get("season") or state.get("season"))
    current = int(state.get("week") or 1) if str(state.get("season")) == str(season) else 1
    return League("sleeper", league_id, lg.get("name", "Sleeper league"), season, current,
                  slots, [p for p in positions if p not in SLEEPER_SLOTS],
                  float((lg.get("scoring_settings") or {}).get("rec", 0.0)), teams)


def sleeper_matchups(league, week):
    games = {}
    for m in _sleeper(f"/league/{league.league_id}/matchups/{week}") or []:
        if m.get("matchup_id") is not None:
            games.setdefault(m["matchup_id"], []).append(m["roster_id"])
    return _pair(tuple(v) for v in games.values() if len(v) == 2)


# ---------------------------------------------------------------------------
# ESPN  (unofficial API used by the ESPN fantasy website)
# ---------------------------------------------------------------------------
ESPN = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leagues/{league_id}"
ESPN_SLOTS = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 16: "DST", 17: "K", 23: "FLEX",
              7: "SUPER_FLEX", 3: "WRRB_FLEX", 5: "REC_FLEX"}
ESPN_IGNORE = {20, 21}                                  # bench, IR
ESPN_POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
ESPN_TEAMS = {1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET",
              9: "GB", 10: "TEN", 11: "IND", 12: "KC", 13: "LV", 14: "LA", 15: "MIA", 16: "MIN",
              17: "NE", 18: "NO", 19: "NYG", 20: "NYJ", 21: "PHI", 22: "ARI", 23: "PIT",
              24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WAS", 29: "CAR", 30: "JAX",
              33: "BAL", 34: "HOU"}
ESPN_RECEPTION_STAT = 53


def _espn(league_id, season, views, espn_s2=None, swid=None, extra=None):
    cookies = {}
    if espn_s2 and swid:
        cookies = {"espn_s2": espn_s2.strip(), "SWID": swid.strip()}
    params = [("view", v) for v in views] + list((extra or {}).items())
    r = _get(ESPN.format(season=season, league_id=str(league_id).strip()), params=params,
             cookies=cookies)
    if r.status_code in (401, 403):
        raise LeagueSyncError("This ESPN league is private. Add your espn_s2 and SWID cookies "
                              "(see the help text) and try again.")
    if r.status_code == 404:
        raise LeagueSyncError(f"No ESPN league {league_id} for the {season} season.")
    if r.status_code != 200:
        raise LeagueSyncError(f"ESPN returned {r.status_code}.")
    return r.json()


def fetch_espn(league_id, season, espn_s2=None, swid=None):
    d = _espn(league_id, season, ["mTeam", "mRoster", "mSettings"], espn_s2, swid)
    settings = d.get("settings", {})
    counts = (settings.get("rosterSettings") or {}).get("lineupSlotCounts", {})
    slots, unsupported = [], []
    for sid, n in counts.items():
        sid, n = int(sid), int(n)
        if n == 0 or sid in ESPN_IGNORE:
            continue
        if sid in ESPN_SLOTS:
            slots += [ESPN_SLOTS[sid]] * n
        else:
            unsupported.append(f"ESPN slot {sid}")
    rec = None
    for item in (settings.get("scoringSettings") or {}).get("scoringItems", []):
        if item.get("statId") == ESPN_RECEPTION_STAT:
            rec = float(item.get("points", 0))
    rec = 0.0 if rec is None else rec

    members = {m["id"]: m for m in d.get("members", [])}
    teams = []
    for t in d.get("teams", []):
        name = t.get("name") or f"{t.get('location', '')} {t.get('nickname', '')}".strip()
        owner_ids = t.get("owners") or []
        m = members.get(owner_ids[0], {}) if owner_ids else {}
        owner = (m.get("displayName") or f"{m.get('firstName', '')} {m.get('lastName', '')}".strip()
                 or "Unknown owner")
        players = []
        for e in (t.get("roster") or {}).get("entries", []):
            p = (e.get("playerPoolEntry") or {}).get("player", {})
            pos = ESPN_POS.get(p.get("defaultPositionId"))
            team = ESPN_TEAMS.get(p.get("proTeamId"))
            if pos == "DST" or e.get("playerId", 0) < 0:
                players.append({"platform_id": f"DST_{team}", "name": f"{team} DST",
                                "position": "DST", "team": team})
            else:
                players.append({"platform_id": str(e["playerId"]), "name": p.get("fullName"),
                                "position": pos, "team": team})
        teams.append(LeagueTeam(str(t["id"]), name or f"Team {t['id']}", owner, players))

    status = d.get("status", {})
    current = int(d.get("scoringPeriodId") or status.get("currentMatchupPeriod") or 1)
    return League("espn", str(league_id), settings.get("name", "ESPN league"), int(season),
                  current, _ordered(slots), unsupported, rec, teams)


def espn_matchups(league, week, espn_s2=None, swid=None):
    d = _espn(league.league_id, league.season, ["mMatchup"], espn_s2, swid,
              extra={"scoringPeriodId": week})
    return _pair((g.get("home", {}).get("teamId"), g.get("away", {}).get("teamId"))
                 for g in d.get("schedule", []) if g.get("matchupPeriodId") == week)


# ---------------------------------------------------------------------------
# Yahoo  (https://developer.yahoo.com/fantasysports/guide/)
# ---------------------------------------------------------------------------
YAHOO_AUTH = "https://api.login.yahoo.com/oauth2/request_auth"
YAHOO_TOKEN = "https://api.login.yahoo.com/oauth2/get_token"
YAHOO_API = "https://fantasysports.yahooapis.com/fantasy/v2"
YAHOO_SLOTS = {"QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE", "K": "K", "DEF": "DST",
               "W/R/T": "FLEX", "W/R": "WRRB_FLEX", "W/T": "REC_FLEX", "Q/W/R/T": "SUPER_FLEX"}
YAHOO_IGNORE = {"BN", "IR", "IR+", "NA"}
YAHOO_RECEPTION_STAT = 11
YAHOO_TOKEN_FILE = DATA / "yahoo_token.json"


def yahoo_auth_url(client_id):
    return YAHOO_AUTH + "?" + urlencode({"client_id": client_id.strip(), "redirect_uri": "oob",
                                         "response_type": "code", "language": "en-us"})


def _yahoo_token_request(client_id, client_secret, data):
    try:
        r = requests.post(YAHOO_TOKEN, data=data, auth=(client_id.strip(), client_secret.strip()),
                          headers=HEADERS, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise LeagueSyncError(f"Couldn't reach Yahoo: {e}") from e
    if r.status_code != 200:
        raise LeagueSyncError(f"Yahoo sign-in failed ({r.status_code}). Check the client id, "
                              "secret and code, then try again.")
    tok = r.json()
    tok["expires_at"] = time.time() + int(tok.get("expires_in", 3600)) - 60
    tok["client_id"], tok["client_secret"] = client_id.strip(), client_secret.strip()
    return tok


def yahoo_exchange_code(client_id, client_secret, code):
    """Trade the code Yahoo shows after approval for an access + refresh token."""
    return _yahoo_token_request(client_id, client_secret, {
        "grant_type": "authorization_code", "redirect_uri": "oob", "code": code.strip()})


def _yahoo_fresh(token):
    if time.time() < token.get("expires_at", 0):
        return token
    new = _yahoo_token_request(token["client_id"], token["client_secret"], {
        "grant_type": "refresh_token", "redirect_uri": "oob",
        "refresh_token": token["refresh_token"]})
    new.setdefault("refresh_token", token["refresh_token"])
    token.update(new)
    return token


def save_yahoo_token(token):
    DATA.mkdir(exist_ok=True)
    YAHOO_TOKEN_FILE.write_text(json.dumps(token))


def load_yahoo_token():
    try:
        return json.loads(YAHOO_TOKEN_FILE.read_text())
    except (OSError, ValueError):
        return None


def _yahoo(token, path):
    token = _yahoo_fresh(token)
    try:
        r = requests.get(f"{YAHOO_API}/{path}", params={"format": "json"}, timeout=TIMEOUT,
                         headers={**HEADERS, "Authorization": f"Bearer {token['access_token']}"})
    except requests.RequestException as e:
        raise LeagueSyncError(f"Couldn't reach Yahoo: {e}") from e
    if r.status_code == 401:
        raise LeagueSyncError("Yahoo login expired or was revoked. Sign in to Yahoo again.")
    if r.status_code in (400, 404):
        raise LeagueSyncError(f"Yahoo couldn't find that league ({r.status_code}). Check the id.")
    if r.status_code != 200:
        raise LeagueSyncError(f"Yahoo returned {r.status_code}.")
    return r.json()["fantasy_content"]


def _merge(items):
    """Yahoo returns objects as lists of one-key dicts; merge them into one dict."""
    out = {}
    for it in items if isinstance(items, list) else [items]:
        if isinstance(it, dict):
            out.update(it)
        elif isinstance(it, list):
            out.update(_merge(it))
    return out


def _find(obj, key):
    """Every value stored under `key` anywhere inside a nested Yahoo response."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            else:
                yield from _find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _find(v, key)


def yahoo_user_leagues(token):
    """[(league_id, name)] for the signed-in Yahoo user's current NFL leagues."""
    fc = _yahoo(token, "users;use_login=1/games;game_keys=nfl/leagues")
    out = []
    for lg in _find(fc, "league"):
        meta = _merge(lg)
        if "league_id" in meta:
            out.append((str(meta["league_id"]), meta.get("name", f"League {meta['league_id']}")))
    return out


def fetch_yahoo(token, league_id):
    game = _yahoo(token, "game/nfl")
    game_key = _merge(next(_find(game, "game")))["game_key"]
    key = f"{game_key}.l.{str(league_id).strip()}"

    settings_fc = _yahoo(token, f"league/{key}/settings")
    meta = _merge(next(_find(settings_fc, "league")))
    settings = _merge(next(_find(settings_fc, "settings")))
    slots, unsupported = [], []
    for rp in _find(settings.get("roster_positions", []), "roster_position"):
        pos, n = rp.get("position"), int(rp.get("count", 1))
        if pos in YAHOO_IGNORE:
            continue
        if pos in YAHOO_SLOTS:
            slots += [YAHOO_SLOTS[pos]] * n
        else:
            unsupported.append(pos)
    rec = 0.0
    for st in _find(settings.get("stat_modifiers", {}), "stat"):
        if int(st.get("stat_id", -1)) == YAHOO_RECEPTION_STAT:
            rec = float(st.get("value", 0))

    teams_fc = _yahoo(token, f"league/{key}/teams/roster")
    teams = []
    for team in _find(teams_fc, "team"):
        tmeta = _merge(team[0]) if isinstance(team, list) else _merge(team)
        managers = [m.get("manager", {}) for m in tmeta.get("managers", [])]
        owner = (managers[0].get("nickname") if managers else None) or "Unknown owner"
        players = []
        for p in _find(team, "player"):
            pm = _merge(p[0]) if isinstance(p, list) else _merge(p)
            pos = pm.get("display_position", "")
            team_abbr = _team(pm.get("editorial_team_abbr", ""))
            if pos == "DEF":
                players.append({"platform_id": f"DST_{team_abbr}", "name": f"{team_abbr} DST",
                                "position": "DST", "team": team_abbr})
            else:
                players.append({"platform_id": str(pm.get("player_id")),
                                "name": (pm.get("name") or {}).get("full"),
                                "position": pos.split(",")[0], "team": team_abbr})
        teams.append(LeagueTeam(str(tmeta.get("team_key")), tmeta.get("name", "Team"), owner,
                                players))

    league = League("yahoo", str(league_id), meta.get("name", "Yahoo league"),
                    int(meta.get("season", 0) or 0), int(meta.get("current_week", 1) or 1),
                    _ordered(slots), unsupported, rec, teams)
    league.yahoo_key = key
    return league


def yahoo_matchups(league, week, token):
    fc = _yahoo(token, f"league/{league.yahoo_key}/scoreboard;week={week}")
    pairs = []
    for m in _find(fc, "matchup"):
        keys = [(_merge(t[0]) if isinstance(t, list) else _merge(t)).get("team_key")
                for t in _find(m, "team")]
        if len(keys) == 2:
            pairs.append(tuple(keys))
    return _pair(pairs)


# ---------------------------------------------------------------------------
# Matchups for any platform, and player id mapping
# ---------------------------------------------------------------------------
def fetch_matchups(league, week, creds=None):
    """Fill league.matchups[week] (cached on the League object)."""
    if week in league.matchups:
        return league.matchups[week]
    creds = creds or {}
    if league.platform == "sleeper":
        league.matchups[week] = sleeper_matchups(league, week)
    elif league.platform == "espn":
        league.matchups[week] = espn_matchups(league, week, creds.get("espn_s2"), creds.get("swid"))
    else:
        league.matchups[week] = yahoo_matchups(league, week, creds["token"])
    return league.matchups[week]


ID_COLUMN = {"sleeper": "sleeper_id", "espn": "espn_id", "yahoo": "yahoo_id"}
ID_TABLE = DATA / "ff_playerids.csv"


def load_id_table(max_age_hours=24):
    """nflverse/DynastyProcess player id table, cached in data/ for a day."""
    if ID_TABLE.exists() and time.time() - ID_TABLE.stat().st_mtime < max_age_hours * 3600:
        return pd.read_csv(ID_TABLE, dtype=str)
    import nflreadpy as nfl
    ids = nfl.load_ff_playerids().to_pandas()
    keep = ["gsis_id", "sleeper_id", "espn_id", "yahoo_id", "name", "position", "team"]
    ids = ids[keep].copy()
    for c in ["sleeper_id", "espn_id", "yahoo_id"]:     # 9221.0 -> "9221"
        ids[c] = pd.to_numeric(ids[c], errors="coerce").astype("Int64").astype(str)
    DATA.mkdir(exist_ok=True)
    ids.to_csv(ID_TABLE, index=False)
    return ids.astype(str)


def map_players(league, players_known, id_table):
    """Translate every roster to model player ids.

    players_known: DataFrame with player_id, player_display_name, position (the
    players the app can project). Returns ({team_id: [player_id, ...]},
    [description of players that couldn't be matched]).
    """
    col = ID_COLUMN[league.platform]
    to_gsis = dict(zip(id_table[col], id_table["gsis_id"]))
    names = id_table.set_index(col)["name"].to_dict()
    known = set(players_known["player_id"])
    by_name = {}
    for pid, name, pos in players_known[["player_id", "player_display_name", "position"]].itertuples(index=False):
        by_name.setdefault((normalize(str(name)), pos), pid)

    rosters, unmatched = {}, []
    for t in league.teams:
        ids = []
        for p in t.players:
            pid = p["platform_id"]
            if pid.startswith("DST_"):
                gid = pid
            else:
                gid = to_gsis.get(pid)
                if (gid is None or gid not in known) and p.get("name"):
                    gid = by_name.get((normalize(p["name"]), p.get("position")), gid)
            if gid in known:
                ids.append(gid)
            else:
                label = p.get("name") or names.get(pid) or f"{league.platform} id {pid}"
                unmatched.append(f"{label} ({t.name})")
        rosters[t.team_id] = list(dict.fromkeys(ids))
    return rosters, unmatched
