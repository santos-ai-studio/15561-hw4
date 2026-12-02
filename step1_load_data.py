"""
Step 1: Load and clean the data.

What this script does:
  1. Reads the six season files in data/ (one per season).
  2. Keeps only the columns we need and gives them readable names.
  3. Stacks them into one big table, sorted from oldest match to newest.
  4. Checks the data for problems.
  5. Saves the result to data/matches_clean.csv for the next steps.

Run it with:   .venv/bin/python step1_load_data.py
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# Which file belongs to which season. "2021" in the file name means 2020/21.
SEASON_FILES = {
    "2020/21": "E0_2021.csv",
    "2021/22": "E0_2122.csv",
    "2022/23": "E0_2223.csv",
    "2023/24": "E0_2324.csv",
    "2024/25": "E0_2425.csv",
    "2025/26": "E0_2526.csv",
}

# The original files have 100+ columns, mostly betting odds from many
# different bookmakers. We keep only these, and rename them so they're
# easier to read. Left side = name in the file, right side = our name.
COLUMNS_TO_KEEP = {
    # Who played and when
    "Date": "date",
    "Time": "kickoff",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    # The final result. "result" is what we want to predict: H, D or A.
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
    # Match stats. WARNING: these happened DURING the match, so the model
    # must never see them for the match it is predicting (that would be
    # cheating). We keep them only so step 2 can work out each team's
    # *past* form from their *earlier* matches.
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
    "HC": "home_corners",
    "AC": "away_corners",
    "HY": "home_yellows",
    "AY": "away_yellows",
    "HR": "home_reds",
    "AR": "away_reds",
    # Average bookmaker odds before kick-off. We won't feed these to our
    # model; we'll use them at the end to compare our model with the bookies.
    "AvgH": "odds_home",
    "AvgD": "odds_draw",
    "AvgA": "odds_away",
}


def load_one_season(season, file_name):
    """Read one season's CSV and return it as a tidy table.

    Args:
        season (str): Season label stored in the new ``season`` column,
            e.g. ``"2020/21"``.
        file_name (str): CSV file name inside ``data/``.

    Returns:
        pandas.DataFrame: The season's matches with only the columns in
        ``COLUMNS_TO_KEEP``, renamed, with ``season`` first.
    """
    # "utf-8-sig" removes an invisible marker at the start of these files
    # that would otherwise get glued onto the first column name.
    table = pd.read_csv(DATA_DIR / file_name, encoding="utf-8-sig")

    table = table[list(COLUMNS_TO_KEEP)]           # keep only our columns
    table = table.rename(columns=COLUMNS_TO_KEEP)  # give them our names
    table.insert(0, "season", season)              # remember the season
    return table


def check_data(matches):
    """Stop with a clear message if the combined table looks wrong.

    Checks for blank cells, results other than H/D/A, results that
    disagree with the score, seasons without 380 matches and
    duplicated matches.

    Args:
        matches (pandas.DataFrame): All seasons combined, as built in
            ``main``.

    Returns:
        None.

    Raises:
        AssertionError: If any check fails; the message says which.
    """
    # No blank cells anywhere.
    blanks = matches.isna().sum()
    assert blanks.sum() == 0, f"Found blank cells:\n{blanks[blanks > 0]}"

    # The result must only ever be H, D or A.
    assert set(matches["result"]) <= {"H", "D", "A"}, "Unexpected result value"

    # The result must agree with the score.
    expected = matches.apply(
        lambda row: "H" if row.home_goals > row.away_goals
        else "A" if row.home_goals < row.away_goals
        else "D",
        axis=1,
    )
    assert (expected == matches["result"]).all(), "Result doesn't match score"

    # A Premier League season has 20 teams, each playing 38 games = 380.
    per_season = matches.groupby("season").size()
    assert (per_season == 380).all(), f"Wrong number of matches:\n{per_season}"

    # The same two teams shouldn't appear on the same date twice.
    duplicates = matches.duplicated(["date", "home_team", "away_team"]).sum()
    assert duplicates == 0, f"Found {duplicates} duplicated matches"


def main():
    # 1 + 2. Load each season and stack them on top of each other.
    """Load, combine, check and save all six seasons.

    Args:
        None.

    Returns:
        None. Writes ``data/matches_clean.csv`` and prints a summary.
    """
    seasons = [load_one_season(s, f) for s, f in SEASON_FILES.items()]
    matches = pd.concat(seasons, ignore_index=True)

    # Turn the date text ("12/09/2020" = 12 September) into a real date,
    # so the computer can sort it properly.
    matches["date"] = pd.to_datetime(matches["date"], format="%d/%m/%Y")

    # 3. Sort oldest to newest. Order matters a lot later: when we work out
    # a team's "form" for a match, we may only look at games BEFORE it.
    matches = matches.sort_values(["date", "kickoff", "home_team"])
    matches = matches.reset_index(drop=True)

    # 4. Check for problems.
    check_data(matches)

    # 5. Save the clean table.
    out_path = DATA_DIR / "matches_clean.csv"
    matches.to_csv(out_path, index=False)

    # Print a short summary so we can see what we've got.
    print(f"Saved {len(matches)} matches to {out_path.name}")
    print(f"From {matches.date.min():%d %b %Y} to {matches.date.max():%d %b %Y}")
    print(f"{matches.home_team.nunique()} different teams appeared over 6 seasons\n")

    print("How often each result happened:")
    share = matches["result"].value_counts(normalize=True)
    for code, name in [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]:
        print(f"  {name:9} {share[code]:.1%}")

    print("\nHome win share by season:")
    by_season = matches.groupby("season")["result"].apply(lambda r: (r == "H").mean())
    for season, value in by_season.items():
        print(f"  {season}  {value:.1%}")

    print("\nFirst 5 rows:")
    print(matches[["season", "date", "home_team", "away_team",
                   "home_goals", "away_goals", "result"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
