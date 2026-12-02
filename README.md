# Premier League match result predictor

A beginner-friendly machine learning project that predicts Premier League
results — **home win, draw or away win** — from each team's past form.

It trains a logistic regression and a random forest on five seasons
(2020/21 to 2024/25), tests them on the 2025/26 season they never saw, and
compares them with two simple non-AI baselines: "the home team always wins"
and "the bookmakers' favourite wins".

| Approach (tested on 2025/26, 375 matches) | Accuracy |
|---|---|
| Baseline: home team always wins | 42.4% |
| Baseline: bookmakers' favourite wins | 49.9% |
| Logistic regression (20 clues) | 49.1% |
| Random forest (20 clues) | 49.1% |

Open [index.html](index.html) in a browser for the full write-up with charts.

## What's in the folder

| File | What it does |
|---|---|
| `step1_load_data.py` | Combines the six season CSVs into one clean table, with checks |
| `step2_build_features.py` | Builds 20 "clues" per match from each team's previous games only |
| `step3_split_and_baseline.py` | Splits by time and scores the two baselines |
| `step4_logistic_regression.py` | First model: logistic regression on all 20 clues |
| `step5_compare_models.py` | Main comparison: both models vs both baselines, with 4 charts |
| `predict.py` | Type two team names, get a prediction with probabilities |
| `index.html` | Project write-up (problem, data, model, results, limitations) |
| `data/` | Downloaded CSVs plus the files the scripts create |
| `charts/` | Charts created by step 5 |

## How to reproduce everything

Tested on macOS with Python 3.9. Run every command from the project folder.

### 1. Set up Python

Create a private Python environment for this project and install the three
libraries it needs (pandas, scikit-learn, matplotlib):

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

### 2. Download the data

The data comes from [football-data.co.uk](https://www.football-data.co.uk/englandm.php),
one CSV per season. This downloads the six seasons used here into `data/`.
`-L` matters: the site redirects, and without it you get empty files.

```bash
mkdir -p data && for s in 2021 2122 2223 2324 2425 2526; do curl -sSfL -o "data/E0_$s.csv" "https://www.football-data.co.uk/mmz4281/$s/E0.csv"; done
```

The file names mean: `E0` = Premier League, `2021` = the 2020/21 season.
The site updates the current season's file during the season, but finished
seasons don't change, so you should get the same 380 matches per season.

### 3. Run the steps in order

Each step reads the previous step's output.

```bash
.venv/bin/python step1_load_data.py
```

Creates `data/matches_clean.csv` (2,280 matches) and checks it for problems.

```bash
.venv/bin/python step2_build_features.py
```

Creates `data/features.csv` (2,189 matches with 20 clues each). Matches
without at least 5 earlier games for both teams are left out.

```bash
.venv/bin/python step3_split_and_baseline.py
```

Prints the train/test split and the baseline scores.

```bash
.venv/bin/python step4_logistic_regression.py
```

Optional. Trains the first model and writes `data/predictions_logreg.csv`.

```bash
.venv/bin/python step5_compare_models.py
```

The main result. Prints accuracy and confusion matrices for all four
approaches and saves the charts in `charts/`. Takes about a minute.

### 4. Predict a match

```bash
.venv/bin/python predict.py "Arsenal" "Chelsea"
```

The first team is the home team. Run it with no team names to type them in
one pair at a time. Nicknames such as `"man utd"` or `"spurs"` work.
It explains what's wrong if a team name is unknown, a team has fewer than
5 past games, or data is missing.

You can also use it from Python:

```python
from predict import predict_match
predict_match("Arsenal", "Chelsea")["probabilities"]   # {'H': ..., 'D': ..., 'A': ...}
```

Predictions use each team's latest games in the data (up to May 2026), so
they ignore anything that has happened since.

## How it works (short version)

- **Clues only use the past.** For each match, every clue is an average over
  each team's games *before* that match: points, goals scored and conceded,
  and shots on target for and against. Each is taken over the last 5 games
  (current form) and the last 38 games (long-term strength). Step 2 includes
  two checks that no clue uses future games.
- **Split by time, not at random.** Train on 2020/21 to 2024/25, test on
  2025/26, so the model is always predicting games after the ones it learned
  from.
- **Settings chosen fairly.** Each model's settings are picked by "replaying"
  past training seasons; the test season is used only once, at the end.
- **Same results every run.** The random forest uses a fixed random seed
  (`random_state=42`), so re-running gives the same numbers.

## Known limitations

- It never predicts a draw, although 27% of 2025/26 matches were draws.
- It only knows past results and shots: no injuries, transfers, manager
  changes or team news.
- Promoted teams that were in the Premier League years ago reuse that old
  form; newly promoted teams need 5 games before they can be predicted.
- One test season is only 375 matches, so accuracy can move about ±2.5
  percentage points through luck alone.
