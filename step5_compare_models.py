"""
Step 5: Compare two models against two simple baselines, with charts.

The clues (features) all use ONLY games played before each match (built in
step 2, checked for leakage there). For the home team AND the away team:
    - points per game
    - goals scored per game
    - goals conceded per game
    - shots on target per game
    - shots on target conceded per game
each averaged over two windows:
    - last 5 games:  current FORM
    - last 38 games: long-term STRENGTH (about one season)
5 stats x 2 windows x 2 teams = 20 clues.

Home/away is built in by WHERE each clue sits: "home_..." clues always
describe the team playing at home, "away_..." clues the team playing away.
So the model can learn "the home side has an edge" by itself.

We train on 2020/21 to 2024/25 and test on 2025/26 only (step 3's split).

Four ways of predicting each 2025/26 match:
  - Baseline 1: home team always wins             (no AI)
  - Baseline 2: the bookmakers' favourite wins    (no AI: lowest odds wins)
  - Model 1:    logistic regression   (20 clues)
  - Model 2:    random forest         (20 clues)

To show why long-term strength matters, both models are ALSO trained on a
smaller set of 6 clues (points, goals scored, goals conceded over the last
5 games only) and compared with their 20-clue versions.

Charts saved to charts/:
  1_accuracy.png             accuracy of the four approaches
  2_confusion_matrices.png   a confusion matrix for each approach
  3_random_forest_clues.png  which of the 20 clues the forest relied on
  4_6_vs_20_clues.png        6 short-term clues vs all 20 clues

Run it with:   .venv/bin/python step5_compare_models.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts straight to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step3_split_and_baseline import (RESULTS, bookmaker_baseline,
                                      load_train_test, score)

CHART_DIR = Path(__file__).parent / "charts"

STAT_NAMES = {
    "points": "points per game",
    "goals_for": "goals scored",
    "goals_against": "goals conceded",
    "shots_on_target_for": "shots on target",
    "shots_on_target_against": "shots on target conceded",
}
WINDOWS = {"last5": "last 5", "last38": "last 38"}

# All 20 clues from step 2, e.g. "home_points_last38".
ALL_CLUES = [f"{side}_{stat}_{window}"
             for side in ["home", "away"]
             for window in WINDOWS
             for stat in STAT_NAMES]
# The smaller set: points and goals over the last 5 games only.
SHORT_CLUES = [f"{side}_{stat}_last5"
               for side in ["home", "away"]
               for stat in ["points", "goals_for", "goals_against"]]

RESULT_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}

# Chart colours (from a colour-blind-checked palette).
BLUE = "#257de0"          # our models / last-38 clues
ORANGE = "#f47230"        # last-5 clues
GRAY = "#a0a0a0"          # the baselines
LIGHT_BLUE = "#84b9f3"    # 6-clue models  (lighter = fewer clues)
DARK_BLUE = "#1757ac"     # 20-clue models (darker = more clues)
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
HEAT_LIGHT, HEAT_DARK = "#f4f8fd", "#0e3d7e"   # confusion matrix: few -> many


def clue_label(clue):
    """Turn a clue's column name into a readable label.

    Args:
        clue (str): Column name such as ``"home_points_last38"``.

    Returns:
        str: Label such as ``"Home team: points per game (last 38)"``.
    """
    side, rest = clue.split("_", 1)
    stat, window = rest.rsplit("_", 1)
    return f"{side.capitalize()} team: {STAT_NAMES[stat]} ({WINDOWS[window]})"


# ---------------------------------------------------------------- models

def logistic_regression(caution):
    """Build a scaled logistic regression.

    Args:
        caution (float): 1 / C. Larger values keep the weights smaller,
            which reduces overfitting.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted scaler and model.
    """
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1 / caution, max_iter=1000))


def random_forest(max_depth, min_leaf):
    """Build a random forest of 300 decision trees.

    Each tree is a flowchart of yes/no questions trained on a random
    sample of matches; their votes are averaged into probabilities.

    Args:
        max_depth (int | None): Most questions a tree may ask in a row;
            None means no limit.
        min_leaf (int): Fewest training matches behind each answer.

    Returns:
        sklearn.ensemble.RandomForestClassifier: Unfitted forest.
    """
    return RandomForestClassifier(n_estimators=300, max_depth=max_depth,
                                  min_samples_leaf=min_leaf,
                                  random_state=42, n_jobs=-1)


LR_OPTIONS = [{"caution": c} for c in [0.1, 1, 10, 100, 1000]]
RF_OPTIONS = [{"max_depth": d, "min_leaf": m}
              for d in [3, 5, 8, None] for m in [5, 20, 50]]


def probabilities(model, table):
    """Predict H/D/A probabilities using the model's own clues.

    Args:
        model (sklearn estimator): Fitted on a DataFrame, so it knows
            its clue names (``feature_names_in_``).
        table (pandas.DataFrame): Matches containing those clue columns.

    Returns:
        pandas.DataFrame: Columns ``"H"``, ``"D"``, ``"A"``, one row per
        match.
    """
    probs = model.predict_proba(table[model.feature_names_in_])
    return pd.DataFrame(probs, columns=model.classes_)[RESULTS]


def choose_settings(build, options, train, clues):
    """Pick a model's settings using only the training seasons.

    Replays history: learn from the first season and predict the next,
    then learn from the first two, and so on. The settings with the
    lowest average log loss win. The test season is never used.

    Args:
        build (callable): Function that returns an unfitted model, e.g.
            ``logistic_regression``.
        options (list[dict]): Keyword arguments for ``build`` to try.
        train (pandas.DataFrame): Training matches with a ``season``
            column.
        clues (list[str]): Clue columns to train on.

    Returns:
        dict: The best entry from ``options``.
    """
    seasons = sorted(train.season.unique())
    best, best_loss = None, np.inf
    for settings in options:
        losses = []
        for i in range(1, len(seasons)):
            learn = train[train.season.isin(seasons[:i])]
            practice = train[train.season == seasons[i]]
            model = build(**settings).fit(learn[clues], learn.result)
            losses.append(score(probabilities(model, practice),
                                practice.result)[1])
        if np.mean(losses) < best_loss:
            best, best_loss = settings, np.mean(losses)
    return best


def train_model(name, build, options, train, clues):
    """Choose a model's settings, then fit on all training seasons.

    Args:
        name (str): Label printed next to the chosen settings.
        build (callable): Function that returns an unfitted model.
        options (list[dict]): Keyword arguments for ``build`` to try.
        train (pandas.DataFrame): Training matches.
        clues (list[str]): Clue columns to train on.

    Returns:
        sklearn estimator: The fitted model.
    """
    settings = choose_settings(build, options, train, clues)
    print(f"  {name:36} best settings {settings}")
    return build(**settings).fit(train[clues], train.result)


# ---------------------------------------------------------------- charts

def style_axes(ax):
    """Quiet a chart's axes and add light vertical gridlines.

    Args:
        ax (matplotlib.axes.Axes): Axes to style.

    Returns:
        None. Changes ``ax`` in place.
    """
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.xaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt, pad):
    """Write each horizontal bar's value just past its end.

    Args:
        ax (matplotlib.axes.Axes): Axes holding the bars.
        bars (matplotlib.container.BarContainer): Bars from ``barh``.
        fmt (str): Format string for the value, e.g. ``"{:.1f}%"``.
        pad (float): Gap between bar end and label, in x-axis units.

    Returns:
        None. Adds text to ``ax``.
    """
    for bar in bars:
        ax.text(bar.get_width() + pad, bar.get_y() + bar.get_height() / 2,
                fmt.format(bar.get_width()), va="center", color=TEXT,
                fontsize=9)


def chart_accuracy(accuracies, is_model, path):
    """Save a bar chart of each approach's accuracy.

    Args:
        accuracies (dict[str, float]): Approach name -> accuracy (0-1),
            in the order to show top to bottom.
        is_model (dict[str, bool]): Approach name -> True for models,
            False for baselines (sets the bar colour).
        path (pathlib.Path): PNG file to write.

    Returns:
        None. Writes the chart to ``path``.
    """
    names = list(accuracies)[::-1]           # first one at the top
    values = [accuracies[n] * 100 for n in names]
    colors = [BLUE if is_model[n] else GRAY for n in names]

    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    bars = ax.barh(names, values, color=colors, height=0.55)
    label_bars(ax, bars, "{:.1f}%", 0.8)
    ax.axvline(100 / 3, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(100 / 3, -0.55, " random guess (33.3%)",
            color=TEXT_SECONDARY, fontsize=8, va="center")

    ax.set_ylim(-0.8, len(names) - 0.5)
    ax.set_xlim(0, 65)
    ax.set_xlabel("Accuracy on the 2025/26 season (% of matches predicted correctly)",
                  color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(axis="y", labelsize=10, labelcolor=TEXT)
    style_axes(ax)
    ax.set_title("Accuracy: 20-clue models vs simple baselines",
                 loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=22)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                       plt.Rectangle((0, 0), 1, 1, color=GRAY)],
              labels=["Machine learning model", "Simple baseline (no AI)"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              frameon=False, fontsize=9, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_confusion(matrices, accuracies, path):
    """Save a 2x2 grid of confusion matrices on one colour scale.

    Args:
        matrices (dict[str, numpy.ndarray]): Approach name -> 3x3 count
            matrix (rows = real result, columns = prediction, H/D/A).
        accuracies (dict[str, float]): Approach name -> accuracy (0-1),
            shown in each title.
        path (pathlib.Path): PNG file to write.

    Returns:
        None. Writes the chart to ``path``.
    """
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", [HEAT_LIGHT, HEAT_DARK])
    vmax = max(m.max() for m in matrices.values())
    labels = [RESULT_NAMES[r] for r in RESULTS]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=150)
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, cmap=cmap, vmin=0, vmax=vmax)
        row_totals = matrix.sum(axis=1)
        for i in range(3):
            for j in range(3):
                count = matrix[i, j]
                share = count / row_totals[i] if row_totals[i] else 0
                dark_cell = count > vmax * 0.55
                ax.text(j, i, f"{count}\n({share:.0%})", ha="center",
                        va="center", fontsize=11,
                        color="white" if dark_cell else TEXT,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3), labels, fontsize=9, color=TEXT)
        ax.set_yticks(range(3), labels, fontsize=9, color=TEXT)
        ax.set_xlabel("What it predicted", color=TEXT_SECONDARY, fontsize=9)
        ax.set_ylabel("What really happened", color=TEXT_SECONDARY, fontsize=9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{name}\naccuracy {accuracies[name]:.1%}",
                     color=TEXT, fontsize=11, fontweight="bold")

    fig.suptitle("Confusion matrices, 2025/26 season (375 matches)",
                 x=0.03, ha="left", color=TEXT, fontsize=13, fontweight="bold")
    fig.text(0.03, 0.935,
             "Each cell = number of matches (and % of that row). The diagonal, "
             "in bold, is correct predictions.\nDarker = more matches. All "
             "four use the same colour scale. Both models use all 20 clues.",
             color=TEXT_SECONDARY, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def chart_clue_importance(forest, path):
    """Save a chart of how much the forest relied on each clue.

    Bars are coloured by window: last 38 games vs last 5 games.

    Args:
        forest (sklearn.ensemble.RandomForestClassifier): Fitted forest.
        path (pathlib.Path): PNG file to write.

    Returns:
        None. Writes the chart to ``path``.
    """
    importance = pd.Series(forest.feature_importances_,
                           index=forest.feature_names_in_).sort_values()
    colors = [BLUE if c.endswith("last38") else ORANGE for c in importance.index]

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
    bars = ax.barh([clue_label(c) for c in importance.index],
                   importance * 100, color=colors, height=0.6)
    label_bars(ax, bars, "{:.1f}%", 0.15)
    ax.set_xlim(0, importance.max() * 100 * 1.15)
    ax.set_xlabel("How much each clue helped the forest's decisions (% of total)",
                  color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(axis="y", labelcolor=TEXT, labelsize=9)
    style_axes(ax)

    share_38 = importance[importance.index.str.endswith("last38")].sum()
    ax.set_title("Random forest: which of the 20 clues mattered most",
                 loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=44)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                       plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=[f"Last 38 games: long-term strength ({share_38:.0%} in total)",
                      f"Last 5 games: current form ({1 - share_38:.0%} in total)"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1,
              frameon=False, fontsize=9, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_clue_sets(results, bookie, path):
    """Save a chart comparing 6-clue and 20-clue models.

    Two panels: accuracy (higher is better) and log loss (lower is
    better), with the bookmakers as a reference line.

    Args:
        results (dict[tuple[str, int], dict[str, float]]):
            ``(model name, number of clues)`` -> ``{"accuracy": ...,
            "log_loss": ...}``.
        bookie (dict[str, float]): The bookmakers' ``accuracy`` and
            ``log_loss``.
        path (pathlib.Path): PNG file to write.

    Returns:
        None. Writes the chart to ``path``.
    """
    models = ["Logistic regression", "Random forest"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
    panels = [
        ("Accuracy (higher is better)", "accuracy", 100, "{:.1f}%", (0, 60),
         "% of 2025/26 matches predicted correctly"),
        ("Log loss (lower is better)", "log_loss", 1, "{:.3f}", (0.95, 1.10),
         "average log loss (axis starts at 0.95 to show the differences)"),
    ]
    y = np.arange(len(models))
    h = 0.36
    for ax, (title, key, scale, fmt, xlim, xlabel) in zip(axes, panels):
        for offset, clue_set, color in [(h / 2, 6, LIGHT_BLUE),
                                        (-h / 2, 20, DARK_BLUE)]:
            values = [results[(m, clue_set)][key] * scale for m in models]
            bars = ax.barh(y + offset, values, height=h - 0.04, color=color,
                           label=f"{clue_set} clues")
            pad = (xlim[1] - xlim[0]) * 0.015
            label_bars(ax, bars, fmt, pad)
        ref = bookie[key] * scale
        ax.axvline(ref, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
        # Label the bookmakers' line above the bars, so it never overlaps them.
        ax.text(ref, -0.62, f" bookmakers {fmt.format(ref)}",
                color=TEXT_SECONDARY, fontsize=8, ha="left", va="center")
        ax.set_yticks(y, models, color=TEXT, fontsize=10)
        ax.set_ylim(len(models) - 0.5, -0.8)   # flipped: first model on top
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=8.5)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10, pad=8)
        style_axes(ax)
    axes[1].tick_params(axis="y", labelleft=False)

    fig.suptitle("Adding long-term strength (last 38 games) improves both models",
                 x=0.01, ha="left", color=TEXT, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.885,
             "6 clues = points, goals scored and goals conceded over the last 5 "
             "games.   20 clues = 5 stats over the last 5 AND last 38 games.  "
             "Tested on 2025/26.",
             color=TEXT_SECONDARY, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.99, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    """Train all models, print the comparison and save four charts.

    Args:
        None.

    Returns:
        None. Prints results and writes PNG files to ``charts/``.
    """
    train, test = load_train_test()
    actual = test.result.to_numpy()
    print(f"Training on {len(train)} matches (2020/21 to 2024/25), "
          f"testing on {len(test)} matches (2025/26)\n")

    # Train both models on both clue sets. Settings are chosen separately for
    # each, on the training seasons only.
    print("Choosing settings with practice tests on the training seasons:")
    models = {}
    for n_clues, clues in [(20, ALL_CLUES), (6, SHORT_CLUES)]:
        models[("Logistic regression", n_clues)] = train_model(
            f"Logistic regression, {n_clues} clues", logistic_regression,
            LR_OPTIONS, train, clues)
        models[("Random forest", n_clues)] = train_model(
            f"Random forest, {n_clues} clues", random_forest,
            RF_OPTIONS, train, clues)

    # Scores on 2025/26 for every model and the bookmakers.
    results = {}
    for key, model in models.items():
        accuracy, loss = score(probabilities(model, test), actual)
        results[key] = {"accuracy": accuracy, "log_loss": loss}
    bookie_probs, _ = bookmaker_baseline(test)
    accuracy, loss = score(bookie_probs, actual)
    bookie = {"accuracy": accuracy, "log_loss": loss}

    # ---- Main comparison: 20-clue models vs the two baselines.
    top = lambda probs: np.array(RESULTS)[probs.to_numpy().argmax(axis=1)]
    picks = {
        "Baseline: home team always wins": np.full(len(test), "H"),
        "Baseline: bookmakers' favourite wins": top(bookie_probs),
        "Logistic regression": top(probabilities(models[("Logistic regression", 20)], test)),
        "Random forest": top(probabilities(models[("Random forest", 20)], test)),
    }
    is_model = {name: not name.startswith("Baseline") for name in picks}
    accuracies = {name: (p == actual).mean() for name, p in picks.items()}
    matrices = {name: confusion_matrix(actual, p, labels=RESULTS)
                for name, p in picks.items()}

    print("\nACCURACY on 2025/26 (models use all 20 clues)")
    for name, acc in accuracies.items():
        correct = (picks[name] == actual).sum()
        print(f"  {name:38} {acc:6.1%}  ({correct} of {len(test)})")

    print("\nCONFUSION MATRICES (rows = what happened, columns = what was predicted)")
    for name, matrix in matrices.items():
        table = pd.DataFrame(matrix,
                             index=[f"really {RESULT_NAMES[r]}" for r in RESULTS],
                             columns=[f"said {RESULT_NAMES[r]}" for r in RESULTS])
        print(f"\n{name}  (accuracy {accuracies[name]:.1%})")
        print(table.to_string())

    # ---- Does long-term strength help? 6 clues vs 20 clues.
    print("\n6 CLUES vs 20 CLUES on 2025/26")
    print(f"  {'':22} {'clues':>5} {'accuracy':>9} {'log loss':>9}")
    for m in ["Logistic regression", "Random forest"]:
        for n in [6, 20]:
            r = results[(m, n)]
            print(f"  {m:22} {n:>5} {r['accuracy']:>9.1%} {r['log_loss']:>9.3f}")
    print(f"  {'Bookmakers':22} {'':>5} {bookie['accuracy']:>9.1%} "
          f"{bookie['log_loss']:>9.3f}")

    # ---- Charts
    CHART_DIR.mkdir(exist_ok=True)
    chart_accuracy(accuracies, is_model, CHART_DIR / "1_accuracy.png")
    chart_confusion(matrices, accuracies, CHART_DIR / "2_confusion_matrices.png")
    chart_clue_importance(models[("Random forest", 20)],
                          CHART_DIR / "3_random_forest_clues.png")
    chart_clue_sets(results, bookie, CHART_DIR / "4_6_vs_20_clues.png")
    print(f"\nSaved 4 charts to {CHART_DIR.name}/")


if __name__ == "__main__":
    main()
