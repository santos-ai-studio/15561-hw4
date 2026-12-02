"""
Step 2: Build the "clues" (features) the model will learn from.

The golden rule: for every match, the clues may only use information from
matches played BEFORE it. Nothing from the match itself, nothing from later.

What this script does:
  1. Reads data/matches_clean.csv from step 1.
  2. Splits every match into two rows, one per team. ("Arsenal scored 3,
     conceded 0, got 3 points.") This makes it easy to follow one team's
     history no matter if they played at home or away.
  3. For each team and each match, looks back at their previous games:
       - short-term FORM:      their last 5 matches
       - longer-term STRENGTH: their last 38 matches (about one season)
  4. Glues the home team's and away team's clues back onto each match.
  5. Saves the result to data/features.csv.

Run it with:   .venv/bin/python step2_build_features.py
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

SHORT_WINDOW = 5    # "form": how a team has done in its last 5 games
LONG_WINDOW = 38    # "strength": roughly the last season's worth of games
MIN_GAMES = 5       # need at least this many past games to trust the clues

# The per-team numbers we track (from the team's point of view).
STATS = ["points", "goals_for", "goals_against",
         "shots_on_target_for", "shots_on_target_against"]


def one_row_per_team(matches):
    """Split each match into one row for each team.

    Args:
        matches (pandas.DataFrame): Clean matches from step 1, one row
            per match.

    Returns:
        pandas.DataFrame: Two rows per match, seen from each team's side
        (goals and shots on target for and against, points, ``is_home``,
        and ``match_id`` = the match's row index), sorted by team and
        date.
    """
    home = pd.DataFrame({
        "match_id": matches.index,
        "date": matches["date"],
        "team": matches["home_team"],
        "goals_for": matches["home_goals"],
        "goals_against": matches["away_goals"],
        "shots_on_target_for": matches["home_shots_on_target"],
        "shots_on_target_against": matches["away_shots_on_target"],
        "is_home": True,
    })
    away = pd.DataFrame({
        "match_id": matches.index,
        "date": matches["date"],
        "team": matches["away_team"],
        "goals_for": matches["away_goals"],
        "goals_against": matches["home_goals"],
        "shots_on_target_for": matches["away_shots_on_target"],
        "shots_on_target_against": matches["home_shots_on_target"],
        "is_home": False,
    })
    team_rows = pd.concat([home, away], ignore_index=True)

    # 3 points for a win, 1 for a draw, 0 for a loss.
    team_rows["points"] = 0
    team_rows.loc[team_rows.goals_for > team_rows.goals_against, "points"] = 3
    team_rows.loc[team_rows.goals_for == team_rows.goals_against, "points"] = 1

    # Put each team's games in date order, so "previous games" makes sense.
    return team_rows.sort_values(["team", "date"]).reset_index(drop=True)


def past_average(values, window):
    """Average a team's previous games, excluding the current one.

    ``shift(1)`` moves every value down one row, so each match only sees
    the games before it. This is what stops the model from peeking at
    the result it is supposed to predict.

    Args:
        values (pandas.Series): One stat for one team, in date order.
        window (int): Number of previous games to average.

    Returns:
        pandas.Series: The average for each game; NaN where fewer than
        ``MIN_GAMES`` earlier games exist.
    """
    return values.shift(1).rolling(window, min_periods=MIN_GAMES).mean()


def add_past_form(team_rows):
    """Add last-5 and last-38 game averages for every stat.

    Args:
        team_rows (pandas.DataFrame): Output of ``one_row_per_team``.

    Returns:
        pandas.DataFrame: The same table (changed in place) with one new
        column per stat and window, e.g. ``points_last5``.
    """
    by_team = team_rows.groupby("team")
    for stat in STATS:
        team_rows[f"{stat}_last{SHORT_WINDOW}"] = by_team[stat].transform(
            past_average, window=SHORT_WINDOW)
        team_rows[f"{stat}_last{LONG_WINDOW}"] = by_team[stat].transform(
            past_average, window=LONG_WINDOW)
    return team_rows


def attach_to_matches(matches, team_rows):
    """Put the home and away teams' clues side by side.

    Args:
        matches (pandas.DataFrame): Clean matches from step 1.
        team_rows (pandas.DataFrame): Output of ``add_past_form``.

    Returns:
        tuple: ``(features, clue_cols)`` where ``features``
        (pandas.DataFrame) is one row per match with match details, odds
        and ``home_``/``away_`` clue columns, and ``clue_cols``
        (list[str]) is the clue names without the side prefix.
    """
    clue_cols = [c for c in team_rows.columns
                 if c.endswith((f"_last{SHORT_WINDOW}", f"_last{LONG_WINDOW}"))]

    home_clues = (team_rows[team_rows.is_home]
                  .set_index("match_id")[clue_cols].add_prefix("home_"))
    away_clues = (team_rows[~team_rows.is_home]
                  .set_index("match_id")[clue_cols].add_prefix("away_"))

    keep = ["season", "date", "home_team", "away_team",
            "home_goals", "away_goals", "result",
            "odds_home", "odds_draw", "odds_away"]
    return matches[keep].join(home_clues).join(away_clues), clue_cols


def show_example(team_rows, team, date):
    """Print one team's last 5 games and check its clue by hand.

    Args:
        team_rows (pandas.DataFrame): Output of ``add_past_form``.
        team (str): Team name as written in the data.
        date (pandas.Timestamp): Date of the team's match to explain.

    Returns:
        None. Prints the example; an ``assert`` fails if the clue
        doesn't equal the hand-computed average.
    """
    rows = team_rows[team_rows.team == team]
    before = rows[rows.date < date].tail(SHORT_WINDOW)
    this_match = rows[rows.date == date].iloc[0]

    print(f"\nWorked example: {team}'s clues for their match on {date:%d %b %Y}")
    print(f"Their previous {SHORT_WINDOW} games:")
    print(before[["date", "goals_for", "goals_against", "points"]]
          .to_string(index=False))
    print(f"  -> average points from those games: {before.points.mean():.2f}")
    print(f"  -> clue the model will see:         "
          f"{this_match[f'points_last{SHORT_WINDOW}']:.2f}")
    print(f"  (That match itself ended {this_match.goals_for}-"
          f"{this_match.goals_against}, which is NOT part of the clue.)")
    assert abs(before.points.mean() - this_match[f"points_last{SHORT_WINDOW}"]) < 1e-9


def main():
    """Build every match's clues and save them.

    Args:
        None.

    Returns:
        None. Writes ``data/features.csv`` and prints checks.
    """
    matches = pd.read_csv(DATA_DIR / "matches_clean.csv", parse_dates=["date"])

    team_rows = add_past_form(one_row_per_team(matches))
    features, clue_cols = attach_to_matches(matches, team_rows)

    # Some matches don't have enough history: the first weeks of 2020/21
    # (our data starts there) and newly promoted teams' first games, since
    # they weren't in the Premier League before. We can't make fair clues
    # for those, so we leave them out of training and testing.
    has_history = features.notna().all(axis=1)
    print(f"Matches with enough history: {has_history.sum()} of {len(features)}")
    print("Matches left out, by season:")
    print(features[~has_history].groupby("season").size()
          .reindex(features.season.unique(), fill_value=0).to_string())

    features = features[has_history].reset_index(drop=True)
    out_path = DATA_DIR / "features.csv"
    features.to_csv(out_path, index=False)
    print(f"\nSaved {len(features)} matches with "
          f"{len(clue_cols) * 2} clues each to {out_path.name}")

    # Check the leakage protection with a real example from the last season.
    last = matches.iloc[-1]
    show_example(team_rows, last.home_team, last.date)

    # Do the clues actually say anything useful? A quick look: when the home
    # team has been stronger over the last 38 games, do they win more often?
    gap = (features[f"home_points_last{LONG_WINDOW}"]
           - features[f"away_points_last{LONG_WINDOW}"])
    groups = pd.cut(gap, [-3, -0.5, 0.5, 3], labels=[
        "Away team clearly stronger", "About even", "Home team clearly stronger"])
    print("\nDo the clues help? Results split by which team was stronger:")
    table = pd.crosstab(groups, features["result"], normalize="index")
    table = table[["H", "D", "A"]].rename(
        columns={"H": "Home win", "D": "Draw", "A": "Away win"})
    table["Matches"] = groups.value_counts()
    print(table.to_string(float_format=lambda x: f"{x:.0%}"))


if __name__ == "__main__":
    main()
