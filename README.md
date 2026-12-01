# Film Room

*Film Room* is an AI fantasy football assistant: a machine-learning assistant that projects fantasy points for every QB, RB, WR, TE,
kicker and team defense in an upcoming NFL week and recommends which players on your
roster to start or bench.

The models are trained on NFL data since 2018 (via
[nflreadpy](https://github.com/nflverse/nflreadpy)): weekly stats, play-by-play
(red-zone usage, expected points per touch, team and defensive efficiency), Vegas lines,
snap counts, schedules and weather, rosters, and injury reports. There is a separately
tuned model for each position, and about 70 inputs grouped into 12 factors (recent form,
usage & role, matchup, game script, teammate injuries, and more). Scoring defaults to PPR
and can be changed in `src/scoring.py`.

What it does beyond a normal fantasy app's projections:

- **Personalized recommendations**: builds the best lineup from your whole roster,
  explains the closest start/sit calls, and suggests free-agent pickups that would
  improve your lineup (or your chance of winning).
- **Explainable projections**: every projection is broken into factor contributions that
  add up exactly to the gap from a typical player at the position, e.g. *"Projected 25.9 pts
  vs 10.0 for a typical RB: +7.7 Recent form (averaging 40.1 pts over the last 3 games),
  +3.0 Game script (DET favored by 5.5, implied to score 29.0), +1.0 Matchup (ATL has given
  up 10.6 pts/g to RBs lately)..."*
- **Risk analysis**: a floor (10th percentile), ceiling (90th percentile), and a
  Steady / Moderate / Boom-bust label for each player, plus Safe and Upside lineup strategies.
- **Opponent-specific strategy**: enter your opponent's roster and the assistant simulates
  the week 10,000 times to estimate your win probability, then picks the lineup that
  gives you the best chance of winning: safer when you're favored, higher-upside when
  you're the underdog.

## Setup

Requires Python 3.10+. From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then download the data and train the model. The data and model files aren't
stored in git, so everyone needs to run these once after cloning:

```bash
python src/load_data.py      # downloads all tables + play-by-play to data/ (~1 min)
python src/train_model.py    # tunes, evaluates, backtests and saves models/model.joblib (~4 min)
```

Re-run both each week to pick up the latest games (and `load_data.py` again after the
Wednesday/Thursday injury reports). Run all commands from the project root.

## Running the app

```bash
streamlit run src/app.py
```

Then open http://localhost:8501. The site is only available while this command is
running; press Ctrl+C in the terminal to stop it.

- **My lineup**: add your roster to get recommended starters with reasons, the closest
  start/sit calls, your bench, and a **range-of-outcomes chart** (floor-to-ceiling bar per
  player, colored by risk, with the projection and median marked). Optionally add your
  opponent's roster (for win probability, strategy and a margin-of-victory chart) and your
  league's free agents (for pickup suggestions).
- **League sync**: connect a Sleeper, ESPN or Yahoo league (see below); manual roster
  entry stays on the My lineup tab.
- **Outlook**: your players over the next 2-4 weeks: projections, byes, and matchup
  difficulty (Easy / Neutral / Tough from points each defense allows to the position), a
  schedule rating for the span, a labeled chart per player (projection printed on each week,
  opponent under each week, floor-to-ceiling band, byes marked), and the measured
  accuracy for each week ahead.
- **Trades** (all outputs are estimates with 80% ranges; nothing predicts whether another
  manager would accept):
  - *Rest-of-season value*: each player's projected points through a week you choose
    (e.g. before your fantasy playoffs), counting 0 for byes and expected absences, with later
    weeks weighted by their measured accuracy (weight = this week's average error ÷ that
    week's, from the multi-week backtest; never rising with distance) and a 10th-90th
    percentile range from simulated weeks.
  - *Trade analyzer*: pick what you give and get. Both lineups are re-optimized every week
    with and without the trade (byes, bench depth and empty slots count), showing points per
    week, a weekly breakdown, slot-by-slot changes ("+2.9 pts/week at TE"), a verdict
    (favors you above 60% of simulated seasons, favors them below 40%, roughly even in
    between), and injury and roster-hole warnings. Elite players cost a **market premium**:
    trade price = ROS value × (1 + position premium × how elite they are), with premiums of
    50% for RB and WR, 30% TE, 20% QB and 5% K/DST, applied in full to the #1 player at the
    position and falling steeply to nothing outside the top 24 (constants in `src/trades.py`).
    The premium counts in verdicts, in which targets are realistic, and in package ranking. Without the other roster their side is a
    rough estimate from the players' raw value.
  - *Roster holes and trade finder*: your weakest slots versus realistic alternatives
    (players within what your bench surplus could buy), targets ranked by what they'd add to
    your lineup with their injury status, next-4-week schedule, teammate-injury role notes
    and owner (flagged when it's this week's opponent), 1-for-1 and 2-for-1 packages, and
    cautious buy-low / sell-high hints. Packages can use any of your players: your best bench
    surplus plus the players worth more to other managers than to your lineup (e.g. a starter
    you're deep behind; flagged). They rank by: both lineups improve, then a fair market
    price (at least the target's trade price, premium included, overpaying by no more than
    25%), then fit with the other team when their roster is known (you send positions they
    need, i.e. starting slots below the league average, and take from positions they're
    deep at), then balance. Only packages adding at least 0.5 pts/week to you are shown.
- **Player rankings**: projections, floors, ceilings, and risk for every player, with an
  "Explain a player" section.
- **How it works**: what the app does, where the data comes from, the 12 factors (definition,
  example, data used, measured direction and impact by position), what matters most for each
  position (charts), how accurate the projections are (error vs. a 3-game baseline and
  floor/ceiling hit rate per position), and limitations. Every number on this page is read
  from the trained model, not typed in.
- **Why this projection**: for any player (from My lineup or Player rankings), a chart of how
  much each factor pushes the projection above or below a typical player at the position,
  with one sentence per factor. Schedule, matchup, game script and venue are described for
  *both* teams (e.g. "Chicago is coming off a bye with 14 days of rest, Jacksonville has 6, so
  the gap is 8 days in Chicago's favor"), followed by the model's measured effect for that
  player.
- **Explanations: Simple / Detailed** (sidebar) switches all explanatory text. Simple assumes
  no football knowledge and defines every term; Detailed covers EPA, implied totals, shares,
  expected points per touch, rolling windows and how factor contributions are attributed.
- Use the sidebar to pick the season, week, strategy (Auto / Balanced / Safe / Upside),
  and your league's lineup slots (including K and DST). Choosing a past week also shows
  the points each player actually scored.
- The first load takes about 30 seconds while the features are built.

### Syncing your league

Instead of typing in rosters, open the **League sync** tab,
connect, and choose which team is yours. The app fills in your roster, this week's
opponent, your league's free agents (everyone not on a team) and your lineup slots
(including superflex and WR/TE or RB/WR flex spots). Use **Refresh league** after trades
or waivers. With "Remember this league" checked, it reconnects automatically next time
(saved in `data/`, which isn't committed to git).

- **Sleeper**: enter your league ID (the number in sleeper.com/leagues/&lt;ID&gt;) or your
  Sleeper username to pick from your leagues.
- **ESPN**: enter your league ID (the `leagueId=` number in the league's web address).
  Private leagues also need your `espn_s2` and `SWID` cookies: in a browser where you're
  logged in to ESPN, open developer tools → Application (Chrome) or Storage (Firefox) →
  Cookies → espn.com and copy both values.
- **Yahoo**: needs a one-time sign-in. Create an app at developer.yahoo.com/apps/create
  (type *Installed Application*, redirect URI `oob`, permission *Fantasy Sports: Read*),
  paste its client ID and secret into the app (or set `YAHOO_CLIENT_ID` and
  `YAHOO_CLIENT_SECRET`), approve access on Yahoo and paste the code it shows. The login is
  remembered and refreshed automatically.

If your league's scoring differs from the model's (for example half-PPR), the app says so;
set `FF_SCORING=half` (or `std`) and re-run `train_model.py`. Players on a fantasy roster who
have no recent NFL games (or are too new for the player-id table) are listed but can't be
projected.

## Command-line tools

```bash
# Projections for the next unplayed week (or a played week)
python src/predict_week.py
python src/predict_week.py --season 2026 --week 12 --position WR --top 30

# Detailed factor breakdowns
python src/explain.py --player "Gibbs"
python src/explain.py --team DET
python src/explain.py --pos WR --top 15

# Extra evaluation: retrain without each factor group to see what it adds
python src/train_model.py --ablate

# Start/sit recommendations for a roster (one name per line, see example_roster.txt)
python src/lineup.py --roster example_roster.txt
python src/lineup.py --players "Josh Allen, Bijan Robinson, Puka Nacua"
```

## Project structure

| File | Purpose |
|---|---|
| `src/load_data.py` | Download every nflverse table the project uses |
| `src/pbp_utils.py` | Shrink play-by-play to the columns the features need |
| `src/scoring.py` | League scoring rules (PPR / half / standard, K and DST) |
| `src/features.py` | Build the feature table (one row per player or defense per game, plus the upcoming week) |
| `src/modeling.py` | Per-position models, tuning grid, Shapley factor attribution |
| `src/train_model.py` | Tune, evaluate and save the per-position models |
| `src/explain.py` | Factor breakdowns (command line) and explanation helpers for the app |
| `src/predict_week.py` | Project every player in a week (`predict_week`) or several weeks (`predict_weeks`) |
| `src/outlook.py` | Multi-week projection rows, horizon backtest, range widening, schedule strength |
| `src/display.py` | Shared team names, "DET @ ATL" matchup labels, player labels, scoring units, chart colors |
| `src/charts.py` | All charts: range of outcomes, margin of victory, outlook, why-this-projection, factor impact, accuracy |
| `src/content.py` | All explanatory text (Simple and Detailed), including the per-factor sentences |
| `src/injuries.py` | Live availability from injury reports and weekly roster status (IR etc.) |
| `src/lineup.py` | Match a roster and pick the best starting lineup (any flex slot types) |
| `src/league_sync.py` | Load leagues from Sleeper, ESPN and Yahoo and map their players to model ids |
| `src/strategy.py` | Simulations, win probability, risk-based lineups, and pickup suggestions |
| `src/trades.py` | Rest-of-season value, trade analyzer, roster holes, trade finder (pure functions) |
| `tests/test_trades.py` | Unit tests for `trades.py` on toy data |
| `src/app.py` | Streamlit web interface |

## Model performance

Trained on 2018–2024 (tuned on 2024), tested on 2025 and 2026 to date. MAE is the
average error in PPR points per player per game (lower is better); "relevant players"
excludes low-usage backups. The baseline predicts each player's average over their
last 3 games. "Range hit" is how often the actual score landed between the predicted
floor and ceiling (the target is 80%).

| Position | Baseline MAE (relevant) | Model MAE (relevant) | Improvement | Range hit |
|---|---|---|---|---|
| QB | 7.27 | 6.48 | 10.9% | 71% |
| RB | 6.27 | 5.66 | 9.8% | 79% |
| WR | 5.77 | 5.22 | 9.5% | 81% |
| TE | 5.27 | 4.66 | 11.5% | 75% |
| K | 4.23 | 3.80 | 10.1% | 74% |
| DST | 4.70 | 4.02 | 14.5% | 77% |
| **All** | **5.65** | **5.05** | **10.5%** | **77%** |

Start/sit accuracy: for two players at the same position whose real scores differed by
3+ points, the model ranked the higher scorer first 71.6% of the time (baseline: 67.0%).
`train_model.py` prints the full evaluation, including simulated rosters and the average
effect of each factor, and saves it in the model file (`evaluation`: error and range hit rate
by position, pairwise accuracy, simulated lineups, factor impact and measured direction by
position, sample sizes and test period) for the How it works page.

**Projecting further ahead.** `train_model.py` also backtests the multi-week outlook:
from every week 2-15 of the test seasons it projects 1-4 weeks ahead using only what was
known at that point (player history and defenses frozen; no Vegas lines or injury reports
for later weeks), exactly as the app does. Last run (relevant players):

| Week projected | Avg error | 3-game avg error | Range hit rate | Widened by | Hit rate shown |
|---|---|---|---|---|---|
| This week | 5.05 | 5.62 | 77.5% | ×1.00 | 77.5% |
| 1 week later | 5.22 | 5.74 | 78.2% | ×1.03 | 80.0% |
| 2 weeks later | 5.19 | 5.65 | 78.3% | ×1.04 | 80.9% |
| 3 weeks later | 5.27 | 5.71 | 76.6% | ×1.04 | 79.4% |

Error grows modestly (about 4% by three weeks out). The widening factors are fitted on the
2024 season (so later ranges cover as often as next-week ranges did there) and then checked
on 2025-2026. The app reads these numbers from the saved model, so they update when you retrain.
For code (e.g. a trade analyzer), `predict_week.predict_weeks(season, start_week, n_weeks)`
returns per-player, per-week projections; `n_weeks=None` covers the rest of the regular season.

Limitations: players are simulated independently (a QB and their own receivers tend
to have good or bad weeks together, which isn't modeled), and QB and kicker ranges are
a little too narrow.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Troubleshooting

- **`command not found: streamlit`**: activate the virtual environment first (`source .venv/bin/activate`).
- **"Missing or outdated data/model" in the app**: run `load_data.py` and `train_model.py` from the project root.
- **`load_data.py` fails with "File out of specification"**: an nflverse download arrived
  truncated; it retries automatically, so just run it again if it still fails.
- **"Site can't be reached"**: the `streamlit run` command must be running in a terminal.
- **Port 8501 already in use**: run `streamlit run src/app.py --server.port 8502`.
