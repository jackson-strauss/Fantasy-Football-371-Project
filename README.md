# AI Fantasy Football Assistant

A machine-learning assistant that projects fantasy points for every QB, RB, WR, TE,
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
python src/train_model.py    # tunes, evaluates and saves models/model.joblib (~3 min)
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
  start/sit calls, and your bench. Optionally add your opponent's roster (for win
  probability and strategy) and your league's free agents (for pickup suggestions).
- **Player rankings**: projections, floors, ceilings, and risk for every player, with an
  "Explain a player" section.
- **How it works**: a short description of the methods.
- Use the sidebar to pick the season, week, strategy (Auto / Balanced / Safe / Upside),
  and your league's lineup slots (including K and DST). Choosing a past week also shows
  the points each player actually scored.
- The first load takes about 30 seconds while the features are built.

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
| `src/predict_week.py` | Project every player in a week; bridge between the models and the app |
| `src/injuries.py` | Live availability from injury reports and weekly roster status (IR etc.) |
| `src/lineup.py` | Match a roster and pick the best starting lineup |
| `src/strategy.py` | Simulations, win probability, risk-based lineups, and pickup suggestions |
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
effect of each factor.

Limitations: players are simulated independently (a QB and their own receivers tend
to have good or bad weeks together, which isn't modeled), and QB and kicker ranges are
a little too narrow.

## Troubleshooting

- **`command not found: streamlit`**: activate the virtual environment first (`source .venv/bin/activate`).
- **"Missing or outdated data/model" in the app**: run `load_data.py` and `train_model.py` from the project root.
- **`load_data.py` fails with "File out of specification"**: an nflverse download arrived
  truncated; it retries automatically, so just run it again if it still fails.
- **"Site can't be reached"**: the `streamlit run` command must be running in a terminal.
- **Port 8501 already in use**: run `streamlit run src/app.py --server.port 8502`.
