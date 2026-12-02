"""
Predict one match: type a home team and an away team, get probabilities.

Uses the 20-clue logistic regression from step 5 (same accuracy as the
random forest, slightly better probabilities, and simpler). For a real
prediction it is trained on ALL six seasons, and each team's clues come
from its most recent games in the data (up to the end of 2025/26).

Use it from the terminal:
    .venv/bin/python predict.py "Arsenal" "Chelsea"
    .venv/bin/python predict.py            (asks you for team names)

Or from Python:
    from predict import predict_match
    predict_match("Arsenal", "Chelsea")
"""

import difflib
import sys
from pathlib import Path

import pandas as pd

from step2_build_features import (LONG_WINDOW, MIN_GAMES, SHORT_WINDOW, STATS,
                                  one_row_per_team)
from step5_compare_models import ALL_CLUES, logistic_regression

DATA_DIR = Path(__file__).parent / "data"
BEST_CAUTION = 100          # chosen by step 5's practice tests
STALE_AFTER_DAYS = 365      # warn if a team's last game is older than this

# Common ways people write team names -> the name used in the data.
ALIASES = {
    "manchester united": "Man United", "man utd": "Man United",
    "manchester utd": "Man United", "united": "Man United",
    "manchester city": "Man City", "city": "Man City",
    "tottenham hotspur": "Tottenham", "spurs": "Tottenham",
    "wolverhampton": "Wolves", "wolverhampton wanderers": "Wolves",
    "nottingham forest": "Nott'm Forest", "nottingham": "Nott'm Forest",
    "forest": "Nott'm Forest", "notts forest": "Nott'm Forest",
    "newcastle united": "Newcastle", "west ham united": "West Ham",
    "brighton and hove albion": "Brighton", "brighton & hove albion": "Brighton",
    "leeds united": "Leeds", "leicester city": "Leicester",
    "sheffield utd": "Sheffield United", "sheff utd": "Sheffield United",
    "west bromwich albion": "West Brom", "west bromwich": "West Brom",
    "norwich city": "Norwich", "ipswich town": "Ipswich",
    "luton town": "Luton", "afc bournemouth": "Bournemouth",
    "villa": "Aston Villa", "palace": "Crystal Palace",
}

RESULT_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}


class PredictionError(Exception):
    """Problem the user can fix, such as an unknown team name."""


# ---------------------------------------------------------------- loading

def load_history(path=DATA_DIR / "matches_clean.csv"):
    """Read every past match.

    Args:
        path (str | pathlib.Path): Clean matches CSV from step 1.

    Returns:
        pandas.DataFrame: One row per match, ``date`` parsed as dates.

    Raises:
        PredictionError: If the file doesn't exist.
    """
    if not Path(path).exists():
        raise PredictionError(
            f"Can't find {Path(path).name}. Run step1_load_data.py first.")
    matches = pd.read_csv(path, parse_dates=["date"])
    return matches


def train_final_model(path=DATA_DIR / "features.csv"):
    """Train the 20-clue logistic regression on all six seasons.

    Args:
        path (str | pathlib.Path): Features CSV from step 2.

    Returns:
        sklearn.pipeline.Pipeline: The fitted model.

    Raises:
        PredictionError: If the file is missing or lacks clue columns.
    """
    if not Path(path).exists():
        raise PredictionError(
            f"Can't find {Path(path).name}. Run step2_build_features.py first.")
    features = pd.read_csv(path)
    missing = [c for c in ALL_CLUES + ["result"] if c not in features.columns]
    if missing:
        raise PredictionError(
            f"{Path(path).name} is missing columns {missing}. "
            "Re-run step2_build_features.py.")
    return logistic_regression(BEST_CAUTION).fit(features[ALL_CLUES],
                                                 features.result)


# ---------------------------------------------------------------- teams

def resolve_team(name, known_teams):
    """Match what the user typed to a team name in the data.

    Accepts any capitalisation and the nicknames in ``ALIASES``.

    Args:
        name (str): Team name as typed.
        known_teams (set[str]): Team names that appear in the data.

    Returns:
        str: The team name as written in the data.

    Raises:
        PredictionError: If the name is empty or not recognised; the
            message suggests close matches and lists known teams.
    """
    typed = str(name).strip()
    if not typed:
        raise PredictionError("Team name is empty. Please type a team name.")

    by_lower = {team.lower(): team for team in known_teams}
    if typed.lower() in by_lower:
        return by_lower[typed.lower()]
    alias = ALIASES.get(typed.lower())
    if alias in known_teams:
        return alias

    suggestions = difflib.get_close_matches(
        typed.lower(), list(by_lower) + list(ALIASES), n=3, cutoff=0.6)
    suggestions = sorted({by_lower.get(s) or ALIASES[s] for s in suggestions})
    message = f'Unknown team "{typed}".'
    if suggestions:
        message += f" Did you mean: {', '.join(suggestions)}?"
    message += (" Known teams (Premier League 2020/21 to 2025/26): "
                + ", ".join(sorted(known_teams)) + ".")
    raise PredictionError(message)


def team_form(team, team_rows):
    """Average a team's latest 5 and 38 games, as step 2 does.

    For a future match, "games before it" are simply the latest games.

    Args:
        team (str): Team name as written in the data.
        team_rows (pandas.DataFrame): Output of ``one_row_per_team``.

    Returns:
        tuple[dict[str, float], pandas.Timestamp]: ``(form, last)``;
        ``form`` maps clue names without the side prefix (e.g.
        ``"points_last5"``) to values, and ``last`` is the date of the
        team's latest game.

    Raises:
        PredictionError: If the team has fewer than ``MIN_GAMES`` games
            or blank stats in its last 38 games.
    """
    games = team_rows[team_rows.team == team].sort_values("date")

    if len(games) < MIN_GAMES:
        raise PredictionError(
            f"{team} has only {len(games)} past game(s) in the data. "
            f"The model needs at least {MIN_GAMES} to judge a team's form.")

    recent = games.tail(LONG_WINDOW)
    gaps = recent[STATS].isna().sum()
    if gaps.any():
        raise PredictionError(
            f"Missing data for {team} in its last {len(recent)} games: "
            + ", ".join(f"{stat} ({n} blank)" for stat, n in gaps[gaps > 0].items())
            + ". Check the CSV files in data/ and re-run step 1.")

    form = {}
    for stat in STATS:
        form[f"{stat}_last{SHORT_WINDOW}"] = games[stat].tail(SHORT_WINDOW).mean()
        form[f"{stat}_last{LONG_WINDOW}"] = recent[stat].mean()
    return form, games.date.max()


# ---------------------------------------------------------------- predict

_cache = {}


def _load_once():
    """Load the data and train the model on the first call only.

    Args:
        None.

    Returns:
        tuple: ``(team_rows, latest, model)``: per-team game rows
        (pandas.DataFrame), the latest match date (pandas.Timestamp),
        and the fitted model (sklearn.pipeline.Pipeline).

    Raises:
        PredictionError: If a data file is missing or incomplete.
    """
    if not _cache:
        matches = load_history()
        _cache["team_rows"] = one_row_per_team(matches)
        _cache["latest"] = matches.date.max()
        _cache["model"] = train_final_model()
    return _cache["team_rows"], _cache["latest"], _cache["model"]


def predict_match(home_team, away_team):
    """Predict a match's result with probabilities.

    Args:
        home_team (str): Home team as typed; nicknames are accepted.
        away_team (str): Away team as typed; nicknames are accepted.

    Returns:
        dict: ``home_team`` and ``away_team`` (str, names as in the
        data), ``probabilities`` (dict mapping ``"H"``, ``"D"``, ``"A"``
        to floats summing to 1), ``most_likely`` (str, one of those
        keys), ``data_up_to`` (pandas.Timestamp, latest match used) and
        ``warnings`` (list[str], e.g. a team's form is out of date).

    Raises:
        PredictionError: For an unknown team, the same team twice, too
            few past games, or missing data.
    """
    team_rows, latest, model = _load_once()
    known = set(team_rows.team)

    home = resolve_team(home_team, known)
    away = resolve_team(away_team, known)
    if home == away:
        raise PredictionError(f"{home} can't play itself. Pick two different teams.")

    home_form, home_last = team_form(home, team_rows)
    away_form, away_last = team_form(away, team_rows)

    clues = {f"home_{k}": v for k, v in home_form.items()}
    clues.update({f"away_{k}": v for k, v in away_form.items()})
    row = pd.DataFrame([clues])[ALL_CLUES]
    probs = dict(zip(model.classes_, model.predict_proba(row)[0]))

    warnings = []
    for team, last in [(home, home_last), (away, away_last)]:
        if (latest - last).days > STALE_AFTER_DAYS:
            warnings.append(
                f"{team}'s last Premier League game in the data was on "
                f"{last:%d %b %Y}, so its form may be out of date.")

    return {
        "home_team": home,
        "away_team": away,
        "probabilities": {r: float(probs[r]) for r in ["H", "D", "A"]},
        "most_likely": max(probs, key=probs.get),
        "data_up_to": latest,
        "warnings": warnings,
    }


def print_prediction(result):
    """Print a prediction with simple text bars.

    Args:
        result (dict): Output of ``predict_match``.

    Returns:
        None. Prints to the terminal.
    """
    names = {"H": f"{result['home_team']} win", "D": "Draw",
             "A": f"{result['away_team']} win"}
    width = max(len(n) for n in names.values())
    print(f"\n{result['home_team']} (home) vs {result['away_team']} (away)")
    for r in ["H", "D", "A"]:
        p = result["probabilities"][r]
        print(f"  {names[r]:<{width}}  {p:5.1%}  {'#' * round(p * 40)}")
    print(f"  Most likely: {names[result['most_likely']]}")
    print(f"  (Based on games up to {result['data_up_to']:%d %b %Y}.)")
    for warning in result["warnings"]:
        print(f"  Warning: {warning}")


def main():
    """Predict from command-line arguments or an interactive prompt.

    With two arguments, predict that match; with none, keep asking for
    team names until an empty line.

    Args:
        None.

    Returns:
        None. Exits with code 1 on a prediction error and 2 on the wrong
        number of arguments.
    """
    if len(sys.argv) == 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    elif len(sys.argv) == 1:
        pairs = None
    else:
        print('Usage: .venv/bin/python predict.py "Home team" "Away team"')
        sys.exit(2)

    if pairs:
        try:
            print_prediction(predict_match(*pairs[0]))
        except PredictionError as error:
            print(f"Error: {error}")
            sys.exit(1)
        return

    print("Type two team names to get a prediction. Press Enter on an empty "
          "line to quit.")
    while True:
        home = input("\nHome team: ").strip()
        if not home:
            break
        away = input("Away team: ").strip()
        if not away:
            break
        try:
            print_prediction(predict_match(home, away))
        except PredictionError as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
