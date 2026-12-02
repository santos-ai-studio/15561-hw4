"""
Step 3: Split the data by time, and set the scores our model has to beat.

Two ideas in this step:

  1. TIME SPLIT. We train on the first five seasons (2020/21 to 2024/25)
     and test on the last one (2025/26). The model never sees a single
     2025/26 match while learning, just like predicting a real future
     season. (Shuffling matches randomly would let it learn from games
     that happened after the ones it's tested on.)

  2. BASELINES. Before building a real model, we score two simple ones:
       - FLOOR:   "always guess home win". Our model must beat this, or it
                  has learned nothing useful.
       - CEILING: the bookmakers. They're professionals with far more
                  information than us. Getting close to them would be great.

We score with two numbers:
  - ACCURACY: how often the top pick was right. Easy to understand.
  - LOG LOSS: how good the probabilities are. Lower is better. Being
    confident and wrong is punished hard: giving the real result 10%
    costs 2.30, giving it 50% costs 0.69, giving it 90% costs 0.11.
    Log loss is the average of these costs over all matches.

Step 4 imports load_train_test() and score() from this file, so the model
is split and scored in exactly the same way as these baselines.

Run it with:   .venv/bin/python step3_split_and_baseline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
TEST_SEASON = "2025/26"
RESULTS = ["H", "D", "A"]   # the order of probability columns everywhere


def load_train_test():
    """Read ``data/features.csv`` and split it by season.

    Args:
        None.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: ``(train, test)``:
        every season before ``TEST_SEASON``, then ``TEST_SEASON`` only.

    Raises:
        AssertionError: If any training match is dated after a test
            match.
    """
    features = pd.read_csv(DATA_DIR / "features.csv", parse_dates=["date"])
    train = features[features.season != TEST_SEASON].reset_index(drop=True)
    test = features[features.season == TEST_SEASON].reset_index(drop=True)

    # Safety check: every training match happened before every test match.
    assert train.date.max() < test.date.min(), "Training data overlaps test!"
    return train, test


def score(probabilities, actual):
    """Score H/D/A probabilities with accuracy and log loss.

    Args:
        probabilities (pandas.DataFrame): One row per match with columns
            ``"H"``, ``"D"`` and ``"A"``; each row sums to 1.
        actual (array-like of str): Real result of each match, in the
            same order.

    Returns:
        tuple[float, float]: ``(accuracy, log_loss)``; accuracy is the
        share of matches whose top pick was right (0-1), and log loss is
        the average of -log(probability given to the real result).
    """
    probabilities = probabilities[RESULTS].to_numpy()
    actual = np.asarray(actual)

    top_pick = np.array(RESULTS)[probabilities.argmax(axis=1)]
    accuracy = (top_pick == actual).mean()

    # The probability the model gave to what really happened, for each match.
    actual_column = pd.Series(actual).map({r: i for i, r in enumerate(RESULTS)})
    prob_of_actual = probabilities[np.arange(len(actual)), actual_column]
    log_loss = -np.log(prob_of_actual).mean()

    return accuracy, log_loss


def always_home_baseline(train, test):
    """Build the "always pick home win" baseline's probabilities.

    Args:
        train (pandas.DataFrame): Training matches; their result shares
            become the probabilities.
        test (pandas.DataFrame): Test matches; only its length is used.

    Returns:
        pandas.DataFrame: Columns ``"H"``, ``"D"``, ``"A"``, the same
        probabilities on every row, one row per test match.
    """
    shares = train.result.value_counts(normalize=True)
    return pd.DataFrame({r: [shares[r]] * len(test) for r in RESULTS})


def bookmaker_baseline(test):
    """Turn average bookmaker odds into probabilities.

    Each probability is 1 / odds, then each row is divided by its total
    to remove the bookmakers' profit margin.

    Args:
        test (pandas.DataFrame): Matches with ``odds_home``,
            ``odds_draw`` and ``odds_away`` columns.

    Returns:
        tuple: ``(probabilities, margin)`` where ``probabilities``
        (pandas.DataFrame) has columns ``"H"``, ``"D"``, ``"A"`` and
        ``margin`` (float) is the average margin removed (0.058 = 5.8%).
    """
    raw = pd.DataFrame({
        "H": 1 / test.odds_home,
        "D": 1 / test.odds_draw,
        "A": 1 / test.odds_away,
    })
    margin = raw.sum(axis=1).mean() - 1
    return raw.div(raw.sum(axis=1), axis=0), margin


def main():
    """Print the split and the baseline scores on the test season.

    Args:
        None.

    Returns:
        None. Prints results only.
    """
    train, test = load_train_test()
    print(f"Training: {len(train)} matches, "
          f"{train.date.min():%b %Y} to {train.date.max():%b %Y} "
          f"({train.season.nunique()} seasons)")
    print(f"Test:     {len(test)} matches, "
          f"{test.date.min():%b %Y} to {test.date.max():%b %Y} ({TEST_SEASON})")

    home_probs = always_home_baseline(train, test)
    bookie_probs, margin = bookmaker_baseline(test)
    print(f"\n(Bookmakers' built-in profit margin: {margin:.1%})")

    # Pure guessing, 1/3 each, for reference.
    random_probs = pd.DataFrame({r: [1 / 3] * len(test) for r in RESULTS})

    print(f"\nScores on the {TEST_SEASON} test season:")
    print(f"  {'':28} {'Accuracy':>9} {'Log loss':>9}")
    # With all three tied at 1/3 there's no real "top pick"; a random pick
    # is right 1 time in 3 on average, so we print that for accuracy.
    _, random_loss = score(random_probs, test.result)
    print(f"  {'Random guess (1/3 each)':28} {1 / 3:>9.1%} {random_loss:>9.3f}")
    for name, probs in [
        ("FLOOR: always home win", home_probs),
        ("CEILING: bookmakers", bookie_probs),
    ]:
        accuracy, loss = score(probs, test.result)
        print(f"  {name:28} {accuracy:>9.1%} {loss:>9.3f}")

    picks = pd.Series(np.array(RESULTS)[bookie_probs.to_numpy().argmax(axis=1)])
    print("\nHow often the bookmakers' favourite was each result:")
    for r, name in [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]:
        print(f"  {name:9} {(picks == r).sum():>3} times")
    print(f"Highest draw probability they gave all season: "
          f"{bookie_probs.D.max():.0%}")


if __name__ == "__main__":
    main()
