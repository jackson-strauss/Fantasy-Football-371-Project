"""All explanatory text in the app, at two levels.

Simple:   for someone who has never played fantasy football. Every term is defined in
          everyday words before it is used.
Detailed: for experienced players: the actual inputs, windows and methods.

Three kinds of content live here:
  * static copy for the How it works page (glossary, factor definitions, limitations),
  * sentence builders that describe one player's factors for one game
    (factor_sentence, summary_sentence), comparing the two teams where it matters,
  * wording for measured numbers read from the model bundle (direction, accuracy).
Nothing here contains a hard-coded accuracy number.
"""
import math

from display import team_short

SIMPLE, DETAILED = "Simple", "Detailed"
LEVELS = (SIMPLE, DETAILED)

POSITION_WORDS = {
    "QB": ("quarterback", "quarterbacks"), "RB": ("running back", "running backs"),
    "WR": ("wide receiver", "wide receivers"), "TE": ("tight end", "tight ends"),
    "K": ("kicker", "kickers"), "DST": ("team defense", "team defenses"),
}


def pos_word(pos, plural=False):
    one, many = POSITION_WORDS.get(pos, (pos, pos + "s"))
    return many if plural else one


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _v(r, col):
    """A numeric value from a row, or None when missing."""
    try:
        x = r.get(col)
    except AttributeError:
        x = None
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _f(x, spec, na="unknown"):
    return na if x is None else format(x, spec)


def ordinal(n):
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _agree(name, singular, plural):
    """Verb agreement for team names: "Chicago has", "the Rams have"."""
    return plural if name.lower().startswith("the ") else singular


def _poss(name):
    """Possessive: "Detroit's", "the Rams'"."""
    return name + ("'" if name.endswith("s") and name.lower().startswith("the ") else "'s")


def _days(n):
    return f"{n:.0f} day" + ("" if round(n) == 1 else "s")


def who(r):
    """How a sentence refers to the player: their name, or "Detroit's defense"."""
    if r.get("position") == "DST":
        return f"{team_short(r.get('team'), capitalize=True)}'s defense"
    return r.get("player_display_name") or r.get("name") or "This player"


def effect_sentence(c, r, level, what="these inputs"):
    """The model's measured, signed contribution for this player (never a claimed cause)."""
    if c is None:
        return ""
    name = who(r)
    if level == SIMPLE:
        if abs(c) < 0.15:
            return f"In the model, this barely changes {name}'s projection ({c:+.1f} points)."
        return (f"In the model, this {'raises' if c > 0 else 'lowers'} {name}'s projection by "
                f"{abs(c):.1f} points.")
    size = "negligible" if abs(c) < 0.15 else "small" if abs(c) < 0.5 else "moderate" if abs(c) < 1.5 else "large"
    return f"Measured contribution of {what} for this player: {c:+.1f} pts ({size})."


# ---------------------------------------------------------------------------
# One sentence (or two) per factor, for one player and one game
# ---------------------------------------------------------------------------
def _recent_form(r, level, c):
    roll3, roll6, career = _v(r, "fp_roll3"), _v(r, "fp_roll6"), _v(r, "fp_career_avg")
    if level == SIMPLE:
        return (f"{who(r)} has scored {_f(roll3, '.1f')} fantasy points per game over the last 3 "
                f"games, {_f(roll6, '.1f')} over the last 6, and {_f(career, '.1f')} per game "
                "since 2018.")
    return (f"Last 3 games {_f(roll3, '.1f')} pts/g, last 6 {_f(roll6, '.1f')}, exponentially "
            f"weighted (half-life 3 games) {_f(_v(r, 'fp_ewm'), '.1f')}, since 2018 "
            f"{_f(career, '.1f')} over {_f(_v(r, 'games_played'), '.0f')} games.")


def _usage(r, level, c):
    pos, name = r.get("position"), who(r)
    snap, tshare = _v(r, "snap_pct_roll3"), _v(r, "target_share_roll3")
    if pos in ("K", "DST"):
        return "Kickers and defenses have no usage numbers, so this factor isn't used for them."
    if level == SIMPLE:
        if pos == "RB":
            return (f"{name} gets {_f(_v(r, 'carry_share_roll3'), '.0%')} of the team's running "
                    f"plays, about {_f(_v(r, 'rz_carries_roll3'), '.1f')} runs a game close to the "
                    f"goal line, and is on the field for {_f(snap, '.0%')} of plays.")
        if pos in ("WR", "TE"):
            return (f"About {_f(tshare, '.0%')} of the passes the team throws go to {name}, who is "
                    f"on the field for {_f(snap, '.0%')} of plays.")
        return (f"{name} throws about {_f(_v(r, 'attempts_roll3'), '.0f')} passes a game and runs "
                f"the ball about {_f(_v(r, 'carries_roll3'), '.1f')} times.")
    if pos == "RB":
        return (f"Carry share {_f(_v(r, 'carry_share_roll3'), '.0%')}, red-zone carries "
                f"{_f(_v(r, 'rz_carries_roll3'), '.1f')}/g (goal-line {_f(_v(r, 'gl_carries_roll3'), '.1f')}), "
                f"target share {_f(tshare, '.0%')}, snap share {_f(snap, '.0%')} (3-game averages).")
    if pos in ("WR", "TE"):
        return (f"Target share {_f(tshare, '.0%')}, air-yards share "
                f"{_f(_v(r, 'air_yards_share_roll3'), '.0%')}, WOPR {_f(_v(r, 'wopr_roll3'), '.2f')}, "
                f"red-zone targets {_f(_v(r, 'rz_targets_roll3'), '.1f')}/g, snap share "
                f"{_f(snap, '.0%')} (3-game averages).")
    return (f"{_f(_v(r, 'attempts_roll3'), '.0f')} pass attempts/g, {_f(_v(r, 'carries_roll3'), '.1f')} "
            f"carries/g, snap share {_f(snap, '.0%')} (3-game averages).")


def _opportunity(r, level, c):
    exp3, over = _v(r, "exp_fp_roll3"), _v(r, "fp_over_exp_roll6")
    if r.get("position") in ("K", "DST"):
        return "Not measured for kickers and defenses."
    if level == SIMPLE:
        s = (f"Judging by where on the field {who(r)} gets the ball, an average player with the "
             f"same chances would score about {_f(exp3, '.1f')} points a game.")
        if over is not None:
            s += (f" Over the last 6 games {who(r)} scored {abs(over):.1f} points a game "
                  f"{'more' if over > 0 else 'less'} than that.")
        return s
    return (f"Expected fantasy points from recent touches/targets (by field position and target "
            f"depth): {_f(exp3, '.1f')}/g over 3 games, {_f(_v(r, 'exp_fp_roll6'), '.1f')} over 6; "
            f"actual minus expected over 6 games: {_f(over, '+.1f')}/g.")


def _matchup(r, level, c, neutral=None):
    pos, team, opp = r.get("position"), r.get("team"), r.get("opponent_team")
    allowed, rank, count = _v(r, "opp_allowed_avg"), _v(r, "opp_rank"), _v(r, "opp_count")
    typical = _v(neutral or {}, "opp_allowed_avg") if neutral else _v(r, "neutral_opp_allowed")
    plural = pos_word(pos, plural=True)
    opp_name, team_name_ = team_short(opp, capitalize=True), team_short(team, capitalize=True)
    against = f"{plural.capitalize()} facing {team_short(opp)}"
    s = f"{against} have scored {_f(allowed, '.1f')} fantasy points per game lately"
    if rank is not None and count is not None:
        s += f", the {ordinal(rank)}-most among the {count:.0f} teams playing this week"
    if typical is not None:
        s += f" (against a typical team: {typical:.1f})"
    s += "."
    if level == DETAILED and pos not in ("K", "DST"):
        s += (f" {_poss(team_name_)} offense: {_f(_v(r, 'team_off_pass_epa'), '+.2f')} EPA per pass, "
              f"{_f(_v(r, 'team_off_rush_epa'), '+.2f')} per run; {_poss(team_short(opp))} defense allows "
              f"{_f(_v(r, 'opp_def_pass_epa'), '+.2f')} per pass and "
              f"{_f(_v(r, 'opp_def_rush_epa'), '+.2f')} per run, with sacks on "
              f"{_f(_v(r, 'opp_def_sack_rate'), '.1%')} of dropbacks (5-game windows).")
    elif level == DETAILED and pos == "DST":
        s += (f" {opp_name} {_agree(opp_name, 'has', 'have')} scored "
              f"{_f(_v(r, 'opp_off_form'), '.1f')} points per game over the last 4 games.")
    return s + " " + effect_sentence(c, r, level, "the matchup inputs")


def _game_script(r, level, c):
    team, opp = r.get("team"), r.get("opponent_team")
    t, o = team_short(team, capitalize=True), team_short(opp)
    tm = team_short(team)                       # mid-sentence form ("the Rams")
    ti, oi, spread, total = (_v(r, "team_implied"), _v(r, "opp_implied"),
                             _v(r, "spread_team"), _v(r, "total_line"))
    tof, oof = _v(r, "team_off_form"), _v(r, "opp_off_form")
    if ti is None or oi is None:
        s = (f"Betting lines for this game aren't out yet. Recent scoring: {tm} "
             f"{_f(tof, '.0f')} points per game, {o} {_f(oof, '.0f')} (last 4 games).")
    elif level == SIMPLE:
        if spread is None or abs(spread) < 0.5:
            side = "the two teams are seen as evenly matched"
        elif spread > 0:
            side = f"{tm} {_agree(tm, 'is', 'are')} expected to win by about {spread:.0f}"
        else:
            side = f"{tm} {_agree(tm, 'is', 'are')} expected to lose by about {-spread:.0f}"
        s = (f"Sportsbooks (betting companies, whose numbers are a good guess at how a game will go) "
             f"expect {tm} to score about {ti:.0f} points and {o} about {oi:.0f}, so {side}.")
    else:
        side = ("pick'em" if spread is None or spread == 0 else
                f"favored by {spread:.1f}" if spread > 0 else f"underdog by {-spread:.1f}")
        s = (f"{t} {side}; implied totals {tm} {ti:.1f}, {o} "
             f"{oi:.1f} (game total {_f(total, '.1f')}). Last 4 games: {tm} scored "
             f"{_f(tof, '.1f')} and allowed {_f(_v(r, 'team_def_form'), '.1f')} per game, "
             f"{o} scored {_f(oof, '.1f')}.")
    return s + " " + effect_sentence(c, r, level, "the game-script inputs")


def _team_offense(r, level, c):
    t = team_short(r.get("team"), capitalize=True)
    plays, pr = _v(r, "team_plays"), _v(r, "team_pass_rate")
    if level == SIMPLE:
        return (f"{t} {_agree(t, 'runs', 'run')} about {_f(plays, '.0f')} plays a game and "
                f"{_agree(t, 'throws', 'throw')} a pass on {_f(pr, '.0%')} of them.")
    return (f"{t}: {_f(plays, '.0f')} plays/g, {_f(pr, '.0%')} pass rate, "
            f"{_f(_v(r, 'team_off_pass_epa'), '+.2f')} EPA/pass, "
            f"{_f(_v(r, 'team_off_rush_epa'), '+.2f')} EPA/rush (5-game windows).")


def _teammate_injuries(r, level, c):
    desc = r.get("tm_inj_desc") or ""
    if not isinstance(desc, str) or not desc:
        return ("None of the main teammates are on the injury report." if level == SIMPLE else
                "No notable teammates on the injury report.")
    vt, vc = _v(r, "tm_vac_targets"), _v(r, "tm_vac_carries")
    if level == SIMPLE:
        return (f"Some teammates are hurt: {desc}. When teammates miss a game, the passes and runs "
                "they would have gotten have to go to someone else.")
    return (f"Injured teammates: {desc}; weighted by their chance of missing, they account for "
            f"{_f(vt, '.0%')} of team targets and {_f(vc, '.0%')} of carries.")


STATUS_WORDS = {"Q": "questionable (might not play)", "Doubtful": "doubtful (probably won't play)",
                "Out": "out (won't play)"}
PRACTICE_WORDS = {"full": "practiced fully", "limited": "practiced on a limited basis",
                  "DNP": "did not practice"}


def _own_injury(r, level, c):
    status = r.get("own_status") or ""
    weeks = _v(r, "own_out_weeks4") or 0
    if not isinstance(status, str) or not status:
        s = f"{who(r)} isn't on this week's injury report."
    elif level == SIMPLE:
        code, _, practice = status.partition(" (")
        s = (f"{who(r)} is listed as {STATUS_WORDS.get(code, code)} and "
             f"{PRACTICE_WORDS.get(practice.rstrip(')'), practice.rstrip(')'))} this week.")
    else:
        s = f"Injury report: {status}."
    if weeks >= 1:
        s += f" Missed {weeks:.0f} of the last 4 weeks."
    return s


def _qb(r, level, c):
    t = team_short(r.get("team"), capitalize=True)
    qbf = _v(r, "team_qb_form")
    new = _v(r, "qb_change") == 1
    if level == SIMPLE:
        return (f"{t}'s starting quarterback (the player who throws the passes) has averaged "
                f"{_f(qbf, '.1f')} fantasy points over the last 6 games"
                + (", and a different quarterback is starting this week." if new else "."))
    return (f"{t} starting QB: {_f(qbf, '.1f')} pts/g over the last 6"
            + ("; QB change this week." if new else "."))


def _rest(r, level, c):
    team, opp = r.get("team"), r.get("opponent_team")
    t, o = team_short(team, capitalize=True), team_short(opp)
    rest, opp_rest = _v(r, "rest_days"), _v(r, "opp_rest")
    if rest is None or opp_rest is None:
        s = "Rest days aren't available for this game."
    else:
        be, have = _agree(t, "is", "are"), _agree(t, "has", "have")
        bye = f" {be} coming off a bye with" if _v(r, "is_post_bye") == 1 else (
            f" {be} on a short week with" if _v(r, "is_short_week") == 1 else f" {have}")
        gap = rest - opp_rest
        s = f"{t}{bye} {rest:.0f} days of rest, {o} {_agree(o, 'has', 'have')} {opp_rest:.0f}"
        s += (", so neither team has a rest advantage." if gap == 0 else
              f", so the gap is {_days(abs(gap))} in {_poss(team_short(team) if gap > 0 else o)} favor.")
        if level == SIMPLE:
            s = "Days of rest = days since each team's last game. " + s
        tags = [w for w, col in [("a division game (rivals who play twice a year)" if level == SIMPLE
                                  else "a divisional game", "is_div"),
                                 ("a prime-time game (night, nationally televised)" if level == SIMPLE
                                  else "a primetime game", "is_primetime")] if _v(r, col) == 1]
        if tags:
            s += " It's " + " and ".join(tags) + "."
    return (s + " " + effect_sentence(c, r, level, "the schedule-and-rest inputs")
            + (" Effects like this are usually small." if level == SIMPLE else
               " Schedule effects are typically small."))


def _weather(r, level, c):
    team, opp = r.get("team"), r.get("opponent_team")
    t, o = team_short(team, capitalize=True), team_short(opp)
    home = _v(r, "is_home") == 1
    dome = _v(r, "is_dome") == 1
    where = f"{t} {_agree(t, 'plays', 'play')} {'at home against' if home else 'away at'} {o}"
    where += (", indoors under a roof." if dome else ", outdoors.") if level == SIMPLE else \
        (" (dome/closed roof)." if dome else " (open air).")
    temp, wind = _v(r, "temp"), _v(r, "wind")
    if temp is not None:
        where += f" Forecast: {temp:.0f}°F, wind {_f(wind, '.0f')} mph."
    elif not dome:
        where += (" The weather isn't known until close to game day, so it isn't used yet."
                  if level == SIMPLE else " No weather data yet (filled in near kickoff).")
    return where + " " + effect_sentence(c, r, level, "the venue/weather inputs")


def _age(r, level, c):
    if r.get("position") in ("K", "DST"):
        return "Not used for kickers and defenses."
    age, yrs, t17 = _v(r, "age"), _v(r, "years_exp"), _v(r, "touches_17")
    if level == SIMPLE:
        return (f"{who(r)} is {_f(age, '.0f')} years old, in year {_f(None if yrs is None else yrs + 1, '.0f')} "
                f"in the league, and has had the ball {_f(t17, '.0f')} times (runs plus catches) in "
                "the last 17 games.")
    return (f"Age {_f(age, '.1f')}, {_f(yrs, '.0f')} years of experience, {_f(t17, '.0f')} touches "
            f"in the last 17 games, {_f(_v(r, 'career_touches'), '.0f')} career touches.")


FACTOR_SENTENCES = {
    "Recent form": _recent_form, "Usage & role": _usage, "Opportunity quality": _opportunity,
    "Matchup": _matchup, "Game script": _game_script, "Team offense": _team_offense,
    "Teammate injuries": _teammate_injuries, "Own injury status": _own_injury,
    "QB situation": _qb, "Schedule & rest": _rest, "Weather & venue": _weather,
    "Age & workload": _age,
}


def factor_sentence(group, r, level=DETAILED, contribution=None, neutral=None):
    """Describe one factor for one player's game, at the requested level."""
    fn = FACTOR_SENTENCES.get(group)
    if fn is None:
        return ""
    if fn is _matchup:
        return fn(r, level, contribution, neutral)
    return fn(r, level, contribution)


def summary_sentence(r, contribs, level=DETAILED, min_effect=0.3):
    """One-line summary: projection vs a typical player, and the biggest reasons."""
    proj, typical = _v(r, "projected") if _v(r, "projected") is not None else _v(r, "proj"), _v(r, "typical")
    pos = r.get("position")
    ups = sorted(((g, v) for g, v in contribs.items() if v >= min_effect), key=lambda x: -x[1])[:3]
    downs = sorted(((g, v) for g, v in contribs.items() if v <= -min_effect), key=lambda x: x[1])[:2]
    if level == SIMPLE:
        s = (f"{who(r)} is projected to score {_f(proj, '.1f')} fantasy points. A typical "
             f"{pos_word(pos)} in an average situation would score about {_f(typical, '.1f')}.")
        if ups:
            s += " Pushing it up: " + ", ".join(f"{g.lower()} ({v:+.1f})" for g, v in ups) + "."
        if downs:
            s += " Pulling it down: " + ", ".join(f"{g.lower()} ({v:+.1f})" for g, v in downs) + "."
        return s
    s = f"Projected {_f(proj, '.1f')} pts vs {_f(typical, '.1f')} for a typical {pos} in an average spot"
    if not ups and not downs:
        return s + ": close to typical in every respect."
    bits = []
    if ups:
        bits.append("lifted by " + ", ".join(f"{g.lower()} ({v:+.1f})" for g, v in ups))
    if downs:
        bits.append("held back by " + ", ".join(f"{g.lower()} ({v:+.1f})" for g, v in downs))
    return s + ": " + "; ".join(bits) + "."


RISK_WORDS = {
    SIMPLE: {"Steady": "more predictable than similar players (a safer choice)",
             "Moderate": "about as predictable as similar players",
             "Boom/bust": "less predictable than similar players: bigger possible highs and lows"},
    DETAILED: {"Steady": "narrower range than similar projections at the position",
               "Moderate": "typical range for this projection",
               "Boom/bust": "wider range than similar projections: more upside, lower floor"},
}


def range_sentence(r, level):
    floor, ceiling, median = _v(r, "floor"), _v(r, "ceiling"), _v(r, "median")
    risk = RISK_WORDS[level].get(r.get("risk"), "")
    if floor is None or ceiling is None:
        return ""
    if level == SIMPLE:
        return (f"Likely range: a bad week would be about {floor:.1f} points and a great week about "
                f"{ceiling:.1f}; {risk}.")
    return (f"10th-90th percentile {floor:.1f}-{ceiling:.1f}, median {_f(median, '.1f')}; {risk}.")


# ---------------------------------------------------------------------------
# How it works page
# ---------------------------------------------------------------------------
WHAT_THE_APP_DOES = {
    SIMPLE: """
**Fantasy football** is a game played alongside the real season of the **NFL** (the
National Football League, the top professional American football league). You build a team of
real NFL players, and every week each of them earns **fantasy points** based on what they
actually do in their real game. Think of it like a stock portfolio: you're betting on players
to perform, and their real-life stats are your returns.

Each week you can only count some of your players. You choose who **starts** (their points
count) and who sits on the **bench** (their points don't count). You also play against one
other person's team that week; whoever's starters score more wins.

This app helps you make those choices. It **projects** (predicts) how many points each player
will score this week, explains why, shows how sure it is, picks your best lineup, estimates
your chance of beating this week's opponent, and suggests players worth adding.
""",
    DETAILED: """
The app projects fantasy points for every QB, RB, WR, TE, kicker and team defense for the
upcoming week (and up to four weeks ahead), with a floor/median/ceiling for each. It
optimizes your lineup for your league's slots, simulates the week 10,000 times to estimate
win probability against your opponent and choose between safer and higher-variance lineups,
suggests waiver pickups, and attributes every projection to 12 factor groups.
""",
}

DATA_SOURCES = {
    SIMPLE: """
Everything comes from **nflverse**, a free public collection of NFL statistics, going back to
the 2018 season and updated during the season:

- **Game stats** for every player in every game (yards, catches, touchdowns...).
- **Play-by-play**: a record of every single play, which tells us where on the field
  players got the ball and how well each team's offense and defense performed.
- **Schedules and betting lines**: who plays whom, home or away, days of rest, and how many
  points sportsbooks expect each team to score.
- **Injury reports** that teams publish each week, and **snap counts** (how often each
  player was on the field).
- **Rosters**: each player's age and years in the league.
""",
    DETAILED: """
All data is pulled with `nflreadpy` (nflverse) for 2018 onward by `src/load_data.py`:
weekly player stats (also used to compute fantasy points under the configured scoring),
play-by-play (slimmed to run/pass plays: field position, air yards, EPA, sacks, QB hits,
TDs), schedules (spread and total lines, rest days, roof, weather, listed starting QBs),
weekly injury reports (game status and practice participation), snap counts (mapped from
PFR to GSIS ids via rosters), team stats (for team-defense scoring) and rosters (birth date,
experience). Live availability in the app also checks weekly roster status (IR, practice
squad) and the latest injury report.
""",
}

GLOSSARY = {
    SIMPLE: [
        ("Fantasy points", "Points a player earns for real-game stats. For example: 1 point for every "
         "10 yards gained running or catching, 4 to 6 points for a touchdown (a score), and minus points "
         "for mistakes like throwing the ball to the other team."),
        ("PPR (point per reception)", "A scoring style where a player also gets 1 point every time "
         "they catch a pass. Half-PPR gives half a point; Standard gives none."),
        ("Positions", "**QB** (quarterback) throws the passes. **RB** (running back) mostly runs with the "
         "ball. **WR** (wide receiver) and **TE** (tight end) catch passes; tight ends also block. "
         "**K** (kicker) kicks field goals. **DST** (team defense) earns points for stopping the "
         "other team: sacks, turnovers, and holding them to few points."),
        ("Roster, start and bench", "Your roster is your whole squad. Each week you pick a few players "
         "to **start**; only their points count. The rest sit on the **bench**, like substitutes who "
         "don't play that week."),
        ("Projection", "The app's best guess for a player's points this week, like a weather forecast "
         "for points: useful, but not a promise."),
        ("Floor and ceiling", "A bad week and a great week. The real score should fall below the floor "
         "about 1 week in 10, and above the ceiling about 1 week in 10."),
        ("Steady vs. boom/bust", "Steady players score close to their projection most weeks, like a "
         "reliable paycheck. Boom/bust players swing between big and small weeks, like a lottery ticket "
         "with better odds."),
        ("Matchup and opponent", "The real NFL team a player faces this week. Some teams are worse at "
         "stopping certain positions, which can mean more points."),
        ("Bye week", "Every NFL team gets one week off during the season. A player on a bye scores zero "
         "that week."),
        ("Typical player", "The app's reference point: an average player at the same position in an "
         "average situation. Each factor shows how far it pushes the projection above or below that."),
    ],
    DETAILED: [
        ("EPA (expected points added)", "Change in expected points (from down, distance and field "
         "position) produced by a play. Offensive EPA per pass/rush measures efficiency; a defense's "
         "EPA allowed measures how much opponents gain against it (lower is better for the defense)."),
        ("Implied team total", "Points a team is expected to score from the betting market: "
         "(game total ± spread) / 2. Captures expected offensive environment and game script."),
        ("Target, carry and snap share", "Share of the team's pass targets / rushing attempts that went to "
         "the player, and share of offensive snaps they played. Measures role, which is stickier week to "
         "week than points."),
        ("Red-zone and goal-line usage", "Carries and targets inside the opponent's 20 (red zone) and 5 "
         "(goal line) yard lines, where touchdowns are most likely."),
        ("Expected points per touch", "What an average carry (by field position) or target (by air yards "
         "and field position) has been worth in fantasy points. Summed per game it measures opportunity "
         "quality independent of results; actual minus expected shows over/under-performance."),
        ("Opponent rank vs. position", "Defenses ranked by fantasy points allowed to the position over "
         "their last 5 games, among the defenses playing that week (1 = most allowed)."),
        ("Rolling windows", "Features use only games before the one being projected: last 3 / last 6 "
         "games, an exponentially weighted average (half-life 3 games), career since 2018, and 4- or "
         "5-game windows for team and defense stats."),
        ("Factor attribution", "Each projection starts from a typical player at the position (every factor "
         "set to the median of fantasy-relevant players) and switches factor groups to the player's real "
         "values in random orders; a group's contribution is its average effect (a Shapley value over "
         "groups). Contributions sum exactly to projection minus the typical baseline."),
    ],
}

# Plain definition, example, data used, and the label of the input whose measured
# relationship gives the factor's direction (see modeling.FACTOR_KEY_FEATURE)
FACTORS = {
    "Recent form": {
        SIMPLE: "How many points the player has scored lately, like judging a student by their last "
                "few test scores.",
        DETAILED: "Rolling fantasy points: last 3 and 6 games, exponentially weighted average, career "
                  "average since 2018, games played.",
        "example": "A receiver who scored 22, 18 and 25 points in the last three games is averaging 21.7.",
        "data": "Weekly player stats.",
        "key": "recent scoring (6-game average)",
    },
    "Usage & role": {
        SIMPLE: "How much the team relies on the player: how often they're on the field and how often "
                "the ball goes to them. Like hours on the schedule at a job.",
        DETAILED: "3-game averages of targets, carries, target/air-yards/carry share, WOPR, pass attempts, "
                  "snap share, red-zone and goal-line carries/targets; last game's snap share.",
        "example": "A running back who gets 70% of the team's runs has a bigger role than one who gets 30%.",
        "data": "Weekly stats, snap counts, play-by-play (red zone).",
        "key": "share of plays on the field (snap share)",
    },
    "Opportunity quality": {
        SIMPLE: "Not just how often a player gets the ball, but how good those chances are. A pass thrown "
                "near the goal line is worth more than one at midfield.",
        DETAILED: "Expected fantasy points from each carry (by field position) and target (by air yards and "
                  "field position), 3- and 6-game averages, plus actual minus expected over 6 games.",
        "example": "Two receivers each get 8 passes, but one gets 3 near the end zone: that one's "
                   "chances are worth more.",
        "data": "Play-by-play.",
        "key": "expected points from recent chances",
    },
    "Matchup": {
        SIMPLE: "How good this week's opponent is at stopping the player's position, judged by how many "
                "points that position has scored against them lately.",
        DETAILED: "Fantasy points allowed to the position (5-game window), opponent defensive EPA per "
                  "pass/rush, sack rate and QB-hit rate, recent points allowed.",
        "example": "If running backs have scored 12 points a game against Atlanta lately (league typical "
                   "is about 8), a running back facing Atlanta has a favorable matchup.",
        "data": "Weekly stats, play-by-play.",
        "key": "points the opponent allows to the position",
    },
    "Game script": {
        SIMPLE: "How the game is expected to go: how many points each team should score and who should "
                "win, based on betting lines.",
        DETAILED: "Point spread, game total, implied team totals for both sides, both teams' recent points "
                  "scored and allowed.",
        "example": "One team is expected to score 28 points and its opponent 17: the first is favored "
                   "by 11.",
        "data": "Schedules (betting lines), scores.",
        "key": "points the team is expected to score",
    },
    "Team offense": {
        SIMPLE: "How busy and how effective the player's whole offense is: how many plays it runs and how "
                "often it passes.",
        DETAILED: "Plays per game, pass rate, offensive EPA per pass and per rush (5-game windows).",
        "example": "A fast-paced team that runs 70 plays a game creates more chances than one that runs 58.",
        "data": "Play-by-play.",
        "key": "plays the team runs per game",
    },
    "Teammate injuries": {
        SIMPLE: "Whether teammates are hurt. If a team's top receiver is out, the passes they would have "
                "caught go to someone else.",
        DETAILED: "Expected points leaving the lineup from injured same-position teammates who outscore the "
                  "player, from other positions, count of players out, and vacated target/carry share, all "
                  "weighted by each injured player's chance of missing.",
        "example": "A backup running back's projection can jump when the starter is ruled out.",
        "data": "Injury reports, weekly stats.",
        "key": "points from hurt teammates at the same position",
    },
    "Own injury status": {
        SIMPLE: "Whether the player is on the injury report this week, and whether they practiced.",
        DETAILED: "Chance of missing (from game status and practice participation), practice level, out "
                  "last week, weeks out in the last 4.",
        "example": "A player listed as 'questionable' who didn't practice is a riskier start.",
        "data": "Injury reports.",
        "key": "chance of missing the game",
    },
    "QB situation": {
        SIMPLE: "How good the team's quarterback (the player who throws the passes) has been lately, and "
                "whether a new one is starting.",
        DETAILED: "Starting QB's 6-game fantasy average and a flag for a change at QB.",
        "example": "The regular starting quarterback is injured and the backup starts this week.",
        "data": "Weekly stats, schedules (listed starters).",
        "key": "the starting QB's recent scoring",
    },
    "Schedule & rest": {
        SIMPLE: "How many days each team has had to rest and prepare, plus whether it's a rivalry "
                "(division) or a night game.",
        DETAILED: "Rest days for both teams, short-week and post-bye flags, divisional and primetime games.",
        "example": "A team coming off its week off (14 days of rest) against one that played 6 days ago.",
        "data": "Schedules.",
        "key": "the team's days of rest",
    },
    "Weather & venue": {
        SIMPLE: "Where the game is played: home or away, indoors or outdoors, and the weather when known.",
        DETAILED: "Home/away, dome or closed roof, temperature and wind (only once available near kickoff).",
        "example": "A road game outdoors in December versus a home game under a roof.",
        "data": "Schedules.",
        "key": "playing at home",
    },
    "Age & workload": {
        SIMPLE: "How old the player is, how experienced, and how much they've been used, since heavy use "
                "can wear players down.",
        DETAILED: "Age at season start, years of experience, touches over the last 17 games, career touches.",
        "example": "A 29-year-old running back with 350 touches in the last 17 games.",
        "data": "Rosters, weekly stats.",
        "key": "age",
    },
}


DIRECTION_CAVEAT = {
    SIMPLE: "These patterns describe how the app's model uses each factor in past games. They are "
            "not proof that one thing causes another.",
    DETAILED: "Directions are rank correlations between one representative input and the group's "
              "contribution on the test seasons: a description of the fitted model, not a causal "
              "estimate. Interactions can make a group's effect depend on other inputs.",
}


def direction_text(group, by_pos, level):
    """Measured direction from the bundle: rank correlation between the factor's key input
    and its contribution, per position. Says only what was measured."""
    key = FACTORS[group]["key"]
    if not by_pos:
        return "Direction not measured." if level == DETAILED else "Not measured."
    pos_up = [p for p, rho in by_pos.items() if rho >= 0.3]
    pos_down = [p for p, rho in by_pos.items() if rho <= -0.3]
    pos_none = [p for p, rho in by_pos.items() if -0.3 < rho < 0.3]
    parts = []
    if level == SIMPLE:
        if pos_up:
            parts.append(f"higher {key} goes with a higher projection for "
                         + ", ".join(pos_word(p, True) for p in pos_up))
        if pos_down:
            parts.append(f"higher {key} goes with a lower projection for "
                         + ", ".join(pos_word(p, True) for p in pos_down))
        if pos_none:
            parts.append("no clear pattern for " + ", ".join(pos_word(p, True) for p in pos_none))
        return "In the test data, " + "; ".join(parts) + "."
    return ("Rank correlation between " + key + " and this factor's contribution (test seasons): "
            + ", ".join(f"{p} {rho:+.2f}" for p, rho in by_pos.items()) + ". "
            "|ρ| < 0.3 is treated as no consistent direction.")


def top_factors_sentence(pos, impacts, level, n=3):
    top = sorted(impacts.items(), key=lambda kv: -kv[1])[:n]
    names = [f"{g.lower()} ({v:.1f} points)" for g, v in top]
    if level == SIMPLE:
        return (f"For {pos_word(pos, True)}, the biggest influences are " + ", ".join(names[:-1])
                + f" and {names[-1]}. The numbers are how far each one moves a typical projection, "
                "up or down, on average.")
    return f"{pos}: " + ", ".join(names) + " (mean |contribution|)."


def accuracy_text(ev, level, scoring_label):
    """Plain-English summary of the saved evaluation."""
    err, rng, pw = ev["error_by_position"]["ALL"], ev["range_by_position"]["ALL"], ev["pairwise"]
    start, end = ev["test_period"]["from"], ev["test_period"]["to"]
    period = f"{start[0]} week {start[1]} to {end[0]} week {end[1]}"
    gain = 1 - err["model_mae"] / err["baseline_mae"]
    sims = {r["position"]: r for r in ev["simulated_lineups"]["rows"]}
    total = sims.get("TOTAL")
    if level == SIMPLE:
        s = (f"We tested the app on games it had never seen ({period}, {err['n']:,} player-games "
             f"of players who matter in fantasy). On average its projections were off by "
             f"**{err['model_mae']:.1f} points**. A simple rule of thumb, \"expect the same as the "
             f"last 3 games\", was off by **{err['baseline_mae']:.1f}**, so the app is about "
             f"**{gain:.0%} closer**.\n\n"
             f"The floor-to-ceiling range is meant to contain the real score 8 times out of 10; it did "
             f"**{rng['inside']:.0%}** of the time.\n\n"
             f"When two players at the same position ended up at least {pw['min_gap']:.0f} points apart, "
             f"the app picked the better one **{pw['model']:.0%}** of the time (the rule of thumb: "
             f"{pw['baseline']:.0%}).")
        if total:
            s += (f" In {ev['simulated_lineups']['trials']} simulated rosters per week, starting the "
                  f"app's picks scored **{total['model_pts']:.1f}** points a week from those starters, "
                  f"versus **{total['baseline_pts']:.1f}** with the rule of thumb and "
                  f"**{total['best_possible']:.1f}** with perfect hindsight.")
        return s + ("\n\nFootball is unpredictable: even good projections miss by several points most "
                    "weeks. Use them to tilt close decisions, not as guarantees.")
    s = (f"Test period {period}; models trained on {ev['train_seasons'][0]}-{ev['train_seasons'][1]} "
         f"(tuned on {ev['validation_season']}). Relevant player-games: {err['n']:,} of "
         f"{ev['rows']['test']:,} test rows (last-3 average ≥ "
         + ", ".join(f"{p} {v:g}" for p, v in ev["relevance_rule"]["min_avg_last3"].items())
         + f"; K/DST all; backups kept when a bigger-scoring teammate's expected loss ≥ "
         f"{ev['relevance_rule']['hurt_teammate_points']:g}). MAE {err['model_mae']:.2f} vs "
         f"{err['baseline_mae']:.2f} for the last-3 baseline ({gain:.1%} lower). 10th-90th range "
         f"coverage {rng['inside']:.1%} (below floor {rng['below_floor']:.1%}, above ceiling "
         f"{rng['above_ceiling']:.1%}). Pairwise start/sit accuracy (pairs ≥ {pw['min_gap']:g} pts "
         f"apart): model {pw['model']:.1%}, baseline {pw['baseline']:.1%}, single global model "
         f"{pw['global']:.1%}, without injury features {pw['no_injury']:.1%}.")
    if total:
        s += (f" Simulated rosters ({ev['simulated_lineups']['trials']} per week/position): starters "
              f"{total['model_pts']:.1f} pts/week vs {total['baseline_pts']:.1f} baseline and "
              f"{total['best_possible']:.1f} hindsight ({total['model_vs_best']:.1%} of optimal).")
    return s + f" Scoring: {scoring_label}."


LIMITATIONS = {
    SIMPLE: [
        ("Injury news arrives late", "Teams announce who's healthy over the week, sometimes just before "
         "the game. Projections can't know about news that hasn't come out yet, so check again close to "
         "game time."),
        ("Players affect each other", "If a quarterback has a great day, the receivers catching the passes "
         "usually do too. The app treats each player's week as separate, so it can't plan around that."),
        ("Small effects are small", "Factors like rest days or playing at home usually move a projection "
         "by less than a point. Don't read too much into them."),
        ("Weather comes late", "The forecast isn't known until near game day, so wind and cold aren't "
         "used for projections made earlier in the week."),
        ("New teams, new roles", "When a player changes teams, their recent numbers came from a different "
         "team, so the projection may lag behind their new role for a few weeks."),
    ],
    DETAILED: [
        ("Injury timing", "Inactives are announced ~90 minutes before kickoff; Wednesday-Friday practice "
         "reports are noisy. The live availability check uses the latest report available when the page "
         "loads."),
        ("Correlated outcomes", "Win-probability simulations draw players independently, so QB-WR stacks, "
         "game-level variance and negative correlations (e.g. RB vs opposing DST) aren't modeled."),
        ("Small effects", "Schedule, venue and similar groups typically contribute well under a point "
         "(see the factor table); their sign can flip with interactions and sampling noise."),
        ("Weather unknown until game day", "Temperature and wind are only filled in near kickoff, so the "
         "model mostly sees them as missing for upcoming games."),
        ("Players new to a team", "Rolling usage, team and QB features describe the old team until enough "
         "games accumulate; mid-season trades and role changes lag by a few games."),
    ],
}

WHY_PANEL_INTRO = {
    SIMPLE: "Each bar shows how much one factor pushes this projection above (blue, right) or below "
            "(red, left) what a typical player at the same position would get. Add them all to the "
            "typical player's number and you get the projection.",
    DETAILED: "Group-level Shapley contributions relative to a typical-player baseline (position "
              "medians); bars sum exactly to projection minus baseline.",
}


METHOD_NOTES = {
    SIMPLE: """
- **Picking your lineup:** the app starts the players with the highest projections in each
  lineup spot, and never starts someone who is injured or on a bye.
- **Chance of winning:** it plays out your week and your opponent's week 10,000 times using each
  player's range of likely scores, and counts how often you come out ahead.
- **Looking ahead:** for the next few weeks it uses what's known today, so later weeks are a bit
  less certain. {horizon}
""",
    DETAILED: """
- **Lineups:** greedy fill of single-position slots, then flex slots from most to least restrictive,
  maximizing projection, floor, ceiling or simulated win probability (Auto).
- **Simulation:** split-normal draws from floor / median-projection / ceiling, zeroed by injury
  play probability; 10,000 common-random-number weeks; players independent.
- **Ranges:** separate 10th/50th/90th percentile models per position, each tuned by pinball loss.
- **Multi-week:** player history and defensive stats frozen at the current week, later weeks
  add schedule context only; no Vegas lines or injury reports beyond next week. {horizon}
""",
}
