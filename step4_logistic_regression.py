"""
Step 4: Train our first real model, a logistic regression.

What logistic regression does, roughly: it gives each clue a weight
("more points per game for the home team -> home win more likely"), adds
them up, and turns the totals into three probabilities that add to 100%.
Training means finding the weights that best fit the past seasons.

What this script does:
  1. Loads the training and test seasons (using step 3's helper).
  2. Chooses how "cautious" the model should be, by testing a few settings
     on the training seasons only (explained below).
  3. Trains the final model on all five training seasons.
  4. Scores it ONCE on the hidden 2025/26 season and compares it with the
     baselines from step 3.
  5. Saves its predictions to data/predictions_logreg.csv.

Run it with:   .venv/bin/python step4_logistic_regression.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step3_split_and_baseline import (RESULTS, always_home_baseline,
                                      bookmaker_baseline, load_train_test,
                                      score)

DATA_DIR = Path(__file__).parent / "data"

# The 20 clues from step 2: every column ending in _last5 or _last38.
def clue_columns(table):
    """List the clue columns in a table.

    Args:
        table (pandas.DataFrame): A features table from step 2.

    Returns:
        list[str]: Columns ending in ``_last5`` or ``_last38``.
    """
    return [c for c in table.columns if c.endswith(("_last5", "_last38"))]


def make_model(caution):
    """Build a scaled logistic regression.

    Scaling puts all clues on the same footing so none gets extra say
    just because its numbers are bigger.

    Args:
        caution (float): 1 / C. Larger values keep the weights smaller,
            which reduces overfitting.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted scaler and model.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1 / caution, max_iter=1000),
    )


def predict_probabilities(model, table):
    """Predict H/D/A probabilities for each match.

    Args:
        model (sklearn.pipeline.Pipeline): Fitted ``make_model`` output.
        table (pandas.DataFrame): Matches with the clue columns.

    Returns:
        pandas.DataFrame: Columns ``"H"``, ``"D"``, ``"A"``, one row per
        match.
    """
    probs = model.predict_proba(table[clue_columns(table)])
    return pd.DataFrame(probs, columns=model.classes_)[RESULTS]


def choose_caution(train, settings):
    """Pick the caution setting using only the training seasons.

    Replays history: learn from the first season and predict the next,
    then learn from the first two, and so on. The setting with the
    lowest average log loss wins. The test season is never used.

    Args:
        train (pandas.DataFrame): Training matches with a ``season``
            column.
        settings (list[float]): Caution values to try.

    Returns:
        float: The best caution value.
    """
    seasons = sorted(train.season.unique())
    print("Choosing the caution setting with practice tests on past seasons:")
    print(f"  {'caution':>8}  {'avg log loss':>12}")

    results = {}
    for caution in settings:
        losses = []
        for i in range(1, len(seasons)):
            learn = train[train.season.isin(seasons[:i])]
            practice = train[train.season == seasons[i]]
            model = make_model(caution).fit(learn[clue_columns(learn)],
                                            learn.result)
            _, loss = score(predict_probabilities(model, practice),
                            practice.result)
            losses.append(loss)
        results[caution] = np.mean(losses)
        print(f"  {caution:>8}  {results[caution]:>12.4f}")

    best = min(results, key=results.get)
    print(f"  -> best: {best}\n")
    return best


def main():
    """Train, score and save the logistic regression.

    Args:
        None.

    Returns:
        None. Prints results and writes
        ``data/predictions_logreg.csv``.
    """
    train, test = load_train_test()

    best_caution = choose_caution(train, settings=[0.1, 1, 10, 100, 1000])

    # Train the final model on all five training seasons.
    model = make_model(best_caution).fit(train[clue_columns(train)],
                                         train.result)

    # The moment of truth: score on 2025/26, which the model has never seen.
    model_probs = predict_probabilities(model, test)
    bookie_probs, _ = bookmaker_baseline(test)

    print(f"Scores on the 2025/26 test season ({len(test)} matches):")
    print(f"  {'':28} {'Accuracy':>9} {'Log loss':>9}")
    for name, probs in [
        ("FLOOR: always home win", always_home_baseline(train, test)),
        ("OUR MODEL", model_probs),
        ("CEILING: bookmakers", bookie_probs),
    ]:
        accuracy, loss = score(probs, test.result)
        print(f"  {name:28} {accuracy:>9.1%} {loss:>9.3f}")

    # What does the model pick, and how often is each pick right?
    picks = pd.Series(np.array(RESULTS)[model_probs.to_numpy().argmax(axis=1)])
    print("\nThe model's picks:")
    for r, name in [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]:
        chosen = picks == r
        right = (test.result[chosen] == r).mean() if chosen.any() else 0
        print(f"  {name:9} picked {chosen.sum():>3} times, right {right:.0%} of those")

    # Are its probabilities honest? If it says "60%" for a group of matches,
    # about 60% of them should really happen.
    print("\nAre the probabilities honest? (home win)")
    print(f"  {'model said':>12} {'matches':>8} {'really happened':>16}")
    bands = pd.cut(model_probs.H, [0, 0.3, 0.45, 0.6, 1])
    for band, group in test.groupby(bands, observed=True):
        said = model_probs.H[group.index].mean()
        print(f"  {said:>12.0%} {len(group):>8} {(group.result == 'H').mean():>16.0%}")

    # How similar are our predictions to the bookmakers'?
    agree = (picks == np.array(RESULTS)[bookie_probs.to_numpy().argmax(axis=1)]).mean()
    print(f"\nOur pick matched the bookmakers' favourite in {agree:.0%} of matches.")

    # A few example predictions from the end of the season.
    examples = test[["date", "home_team", "away_team", "result"]].copy()
    examples[["H", "D", "A"]] = model_probs.round(2)
    print("\nLast 5 matches of the season:")
    print(examples.tail().to_string(index=False))

    # Save every test prediction so we can compare models later.
    out = test[["season", "date", "home_team", "away_team", "result"]].copy()
    out[["prob_H", "prob_D", "prob_A"]] = model_probs.to_numpy()
    out.to_csv(DATA_DIR / "predictions_logreg.csv", index=False)
    print("\nSaved predictions to data/predictions_logreg.csv")


if __name__ == "__main__":
    main()
