"""Shared display helpers: teams and matchups, player labels, scoring units, chart colors.

Use these everywhere a team, matchup or player is shown, so the app reads the same
in tables, explanations, pickups and charts:

    team_label("LAR")                  -> "LA"     (the Rams are "LA" in nflverse data)
    team_name("LA")                    -> "Los Angeles Rams"
    matchup_label("DET", "ATL", 0)     -> "DET @ ATL"
    matchup_label("DET", "ATL", 1)     -> "DET vs ATL"
    opp_label("ATL", 0)                -> "@ ATL"
    player_label("Jahmyr Gibbs", "RB", "DET") -> "Jahmyr Gibbs · RB · DET"
"""
import math

import scoring

# Abbreviation quirks -> the codes the data uses. Old franchise codes appear in
# older seasons (OAK, SD, STL); platforms use LAR / WSH / JAC.
TEAM_ALIASES = {"LAR": "LA", "STL": "LA", "OAK": "LV", "SD": "LAC", "WSH": "WAS", "JAC": "JAX",
                "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}


# Short names for sentences ("Chicago is coming off a bye..."); the two LA and two NY
# teams keep their nicknames so they stay distinct.
TEAM_SHORT = {code: name.rsplit(" ", 1)[0] for code, name in TEAM_NAMES.items()}
TEAM_SHORT.update({"LA": "the Rams", "LAC": "the Chargers", "NYG": "the Giants",
                   "NYJ": "the Jets", "SF": "San Francisco", "TB": "Tampa Bay",
                   "GB": "Green Bay", "KC": "Kansas City", "NE": "New England",
                   "NO": "New Orleans", "LV": "Las Vegas"})


def _missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() in ("", "nan", "None")


def norm_team(abbr):
    """Canonical team code, or None when there isn't one (free agent / unknown)."""
    if _missing(abbr):
        return None
    code = str(abbr).strip().upper()
    return TEAM_ALIASES.get(code, code)


def team_label(abbr):
    """Short code shown in tables and labels ("FA" for players without a team)."""
    return norm_team(abbr) or "FA"


def team_name(abbr):
    """Full team name for tooltips, e.g. "Los Angeles Rams"."""
    code = norm_team(abbr)
    return TEAM_NAMES.get(code, code or "Free agent")


def team_short(abbr, capitalize=False):
    """Name for use in a sentence: "Chicago", "the Rams" ("The Rams" at sentence start)."""
    code = norm_team(abbr)
    name = TEAM_SHORT.get(code, code or "their team")
    return name[0].upper() + name[1:] if capitalize else name


def _home(is_home):
    if _missing(is_home):
        return None
    return bool(int(float(is_home)))


def opp_label(opp, is_home):
    """Opponent as seen from the player's team: "vs ATL" (home), "@ ATL" (away), "BYE"."""
    if _missing(opp):
        return "BYE"
    home = _home(is_home)
    return f"{'@' if home is False else 'vs'} {team_label(opp)}"


def matchup_label(team, opp, is_home):
    """"DET vs ATL" at home, "DET @ ATL" away, "DET (bye)" without a game."""
    if _missing(opp):
        return f"{team_label(team)} (bye)"
    return f"{team_label(team)} {opp_label(opp, is_home)}"


def matchup_long(team, opp, is_home):
    """Full-name version for tooltips: "Detroit Lions at Atlanta Falcons"."""
    if _missing(opp):
        return f"{team_name(team)}: bye week"
    word = "at" if _home(is_home) is False else "vs"
    return f"{team_name(team)} {word} {team_name(opp)}"


def player_label(name, position, team):
    """"Jahmyr Gibbs · RB · DET"; team defenses read "Detroit Lions · DST"."""
    if position == "DST":
        return f"{team_name(team)} · DST"
    return f"{name} · {position} · {team_label(team)}"


def add_matchup_columns(df, team="team", opp="opponent_team", home="is_home"):
    """Add "matchup" (DET @ ATL) and "matchup_long" (full names) columns to a table."""
    df = df.copy()
    homes = df[home] if home in df else [None] * len(df)
    df["matchup"] = [matchup_label(t, o, h) for t, o, h in zip(df[team], df[opp], homes)]
    df["matchup_long"] = [matchup_long(t, o, h) for t, o, h in zip(df[team], df[opp], homes)]
    return df


# ---------------------------------------------------------------------------
# Scoring units
# ---------------------------------------------------------------------------
SCORING_LABELS = {"ppr": "PPR", "half": "Half-PPR", "std": "Standard"}


def scoring_label(name=None):
    name = name or scoring.SCORING_NAME
    return SCORING_LABELS.get(name, name)


def points_unit(name=None):
    """Axis title for fantasy points, e.g. "Fantasy points (PPR)"."""
    return f"Fantasy points ({scoring_label(name)})"


# ---------------------------------------------------------------------------
# Chart colors (validated with the dataviz skill's palette checker, both modes)
# ---------------------------------------------------------------------------
RISK_ORDER = ["Steady", "Moderate", "Boom/bust"]
# Categorical slots 1, 3, 2 of the reference palette: the first three slots pass every
# colorblind check pairwise (also for overlapping marks) in light and dark mode
RISK_COLORS = {"light": ["#2a78d6", "#1baf7a", "#eb6834"],
               "dark": ["#3987e5", "#199e70", "#d95926"]}
SERIES_1 = {"light": "#2a78d6", "dark": "#3987e5"}
INK = {"light": "#0b0b0b", "dark": "#f0efec"}          # primary text ink (markers)
MUTED = {"light": "#898781", "dark": "#898781"}        # axis / secondary marks
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}      # 2px ring around markers

# Factor contributions are two-sided (raises <-> lowers the projection): the diverging
# blue <-> red pair, validated in both modes; zero is a neutral rule
DIVERGING = {"light": {"Raises": "#2a78d6", "Lowers": "#e34948"},
             "dark": {"Raises": "#3987e5", "Lowers": "#e66767"}}
# Before/after comparisons (3-game baseline -> model): one hue, two shades, plus
# hollow vs filled markers so color is not the only difference
BASELINE_SHADE = {"light": "#86b6ef", "dark": "#184f95"}
MODEL_SHADE = {"light": "#1c5cab", "dark": "#6da7ec"}

# Matchup difficulty is two-sided (easy <-> tough): diverging blue <-> red with a
# neutral (no fill) midpoint. Cells also carry a letter so color is never alone.
MATCHUP_FILL = {"Easy": "#b7d3f6", "Tough": "#f4c3c2"}
MATCHUP_TEXT = "#0b0b0b"
MATCHUP_LETTER = {"Easy": "E", "Neutral": "", "Tough": "T"}
