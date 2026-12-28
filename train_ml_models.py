"""Step 2. Compare the models, test them on unseen tweets and save the best one.

Run: python train_ml_models.py   (about three minutes on four cores)
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.sentiment import (BLUE, CHARTS, INK, LABELS, LIGHT, MODEL_FILE, MUTED, SEED, TOKEN_PATTERN, HeavyCleaner,
                           accuracy_interval, chart_style, clean, grouped_split, load_raw, predict, save_json, score,
                           vader_label)


def heavy_tfidf():
    """The first version's features, for text that went through HeavyCleaner."""
    return TfidfVectorizer(max_features=10_000, ngram_range=(1, 2), min_df=2, max_df=0.9)


def light_tfidf():
    """Text almost as written: stop words, punctuation and emoji all stay."""
    return TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=TOKEN_PATTERN, dtype=np.float32)


def candidates():
    """Name -> (text column, unfitted model)."""
    return {
        "Naive Bayes, heavy cleaning": ("heavy", make_pipeline(heavy_tfidf(), MultinomialNB())),
        "Logistic regression, heavy cleaning": (
            "heavy", make_pipeline(heavy_tfidf(), LogisticRegression(max_iter=1000))),
        "Random forest, heavy cleaning": (
            "heavy", make_pipeline(heavy_tfidf(), RandomForestClassifier(100, random_state=SEED, n_jobs=-1))),
        "Naive Bayes, light cleaning": ("text", make_pipeline(light_tfidf(), MultinomialNB())),
        "Logistic regression, light cleaning": (
            "text", make_pipeline(light_tfidf(), LogisticRegression(max_iter=1000))),
    }


def random_split_check(df):
    """Repeat the first version's test, where versions of one tweet land on both sides."""
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["sentiment"])
    result = {"test_rows_with_a_version_in_training": round(float(test["group"].isin(train["group"]).mean()), 4)}
    for name, (column, model) in candidates().items():
        model.fit(train[column], train["sentiment"])
        result[name] = score(test["sentiment"], model.predict(test[column]))
    return result


def evaluate(df):
    train, test = grouped_split(df)
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    results, fitted = {}, {}

    vader = SentimentIntensityAnalyzer()
    for name, column in {"VADER, heavy cleaning": "heavy", "VADER, light cleaning": "text"}.items():
        labels = [vader_label(vader.polarity_scores(t)["compound"]) for t in test[column]]
        results[name] = score(test["sentiment"], labels)
    results["Always guess the most common class"] = score(
        test["sentiment"], [train["sentiment"].mode()[0]] * len(test))

    for name, (column, model) in candidates().items():
        cv = cross_val_score(model, train[column], train["sentiment"], groups=train["group"], cv=folds)
        fitted[name] = model.fit(train[column], train["sentiment"])
        results[name] = {"cv_accuracy": round(float(cv.mean()), 4),
                         **score(test["sentiment"], model.predict(test[column]))}
        print(f"{name}: {results[name]}", flush=True)

    # The choice uses cross-validation on the training tweets. The test tweets only score it.
    best = max(fitted, key=lambda n: results[n]["cv_accuracy"])
    return train, test, results, best, fitted[best], candidates()[best][0]


def describe_best(test, model, column):
    predicted, confidence = predict(model, test[column])
    correct = predicted == test["sentiment"].to_numpy()
    first = ~test["tweet_id"].duplicated().to_numpy()
    matrix = confusion_matrix(test["sentiment"], predicted, labels=LABELS)
    return {
        "accuracy_95_interval": accuracy_interval(correct, test["group"]),
        "accuracy_one_version_per_tweet": round(float(correct[first].mean()), 4),
        "confusion_matrix": {"labels": LABELS, "rows_are_true": matrix.tolist()},
        "accuracy_by_class": {s: round(float(row[i] / row.sum()), 4) for i, (s, row) in enumerate(zip(LABELS, matrix))},
        "by_confidence": [
            {"at_least": t, "share_of_rows": round(float((confidence >= t).mean()), 4),
             "accuracy": round(float(correct[confidence >= t].mean()), 4)}
            for t in (0.0, 0.5, 0.6, 0.7, 0.8)],
        "accuracy_by_brand": {b: round(float(v), 4) for b, v in
                              pd.Series(correct).groupby(test["entity"].to_numpy()).mean().sort_values().items()},
    }


# ---------------------------------------------------------------- charts

def percent_bars(ax, names, values, colors):
    bars = ax.barh(names, [100 * v for v in values], height=0.6, color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=5, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.spines["bottom"].set_visible(False)


def draw_charts(metrics):
    plt = chart_style()
    results, best = metrics["test_results"], metrics["best_model"]
    rows, tweets = metrics["test_rows"], metrics["test_tweets"]

    order = sorted(results, key=lambda n: results[n]["accuracy"])
    fig, ax = plt.subplots(figsize=(9, 4))
    percent_bars(ax, order, [results[n]["accuracy"] for n in order], [BLUE if n == best else LIGHT for n in order])
    ax.set_title("Accuracy on tweets the model has never seen")
    fig.text(0.01, -0.02, f"{rows:,} test rows from {tweets:,} tweets. No version of a test tweet was in training.",
             color=MUTED, fontsize=9)
    fig.savefig(CHARTS / "model_comparison.png")
    plt.close(fig)

    names = [n for n in ("Naive Bayes, heavy cleaning", "Logistic regression, heavy cleaning",
                         "Random forest, heavy cleaning")]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for y, name in enumerate(names):
        fair, leaky = 100 * results[name]["accuracy"], 100 * metrics["random_split"][name]["accuracy"]
        ax.plot([fair, leaky], [y, y], color=LIGHT, lw=3, zorder=1)
        ax.scatter(leaky, y, s=90, color=LIGHT, edgecolor=MUTED, zorder=2, label="Random split" if y == 0 else None)
        ax.scatter(fair, y, s=90, color=BLUE, zorder=2, label="Whole tweets held out" if y == 0 else None)
        ax.annotate(f"{fair:.1f}%", (fair, y), xytext=(-9, 0), textcoords="offset points", ha="right", va="center")
        ax.annotate(f"{leaky:.1f}%", (leaky, y), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(3), [n.split(",")[0] for n in names], color=INK)
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(50, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title("Same models, two ways of testing", pad=32)
    ax.legend(ncols=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0))
    fig.savefig(CHARTS / "split_comparison.png")
    plt.close(fig)

    matrix = np.array(metrics["best_model_details"]["confusion_matrix"]["rows_are_true"])
    share = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 4.6))
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ["#f3f7fd", BLUE]), vmin=0, vmax=85)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{share[i, j]:.0f}%", ha="center", va="center", fontsize=13,
                    color="white" if share[i, j] > 65 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), LABELS, color=INK)
    ax.set_yticks(range(3), LABELS, color=INK)
    ax.set_xticks([0.5, 1.5], minor=True)
    ax.set_yticks([0.5, 1.5], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Model's answer")
    ax.set_ylabel("Actual sentiment")
    ax.set_title("Where each kind of tweet ends up")
    fig.savefig(CHARTS / "confusion_matrix.png")
    plt.close(fig)

    levels = metrics["best_model_details"]["by_confidence"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    percent_bars(ax, ["All tweets" if not r["at_least"] else f"{r['at_least']:.0%} sure or more" for r in levels],
                 [r["accuracy"] for r in levels], [LIGHT] + [BLUE] * (len(levels) - 1))
    for y, r in enumerate(levels):
        ax.text(2, y, f"{r['share_of_rows']:.0%} of tweets", va="center", fontsize=9,
                color="white" if y else INK)
    ax.set_title("Accuracy rises when the model is confident")
    fig.savefig(CHARTS / "confidence.png")
    plt.close(fig)


def main():
    df = clean(load_raw())
    print("Cleaning text the original way...", flush=True)
    df["heavy"] = df["text"].map(HeavyCleaner())
    train, test, results, best, model, column = evaluate(df)
    print("Repeating the random split for comparison...", flush=True)
    metrics = {
        "train_rows": len(train), "train_tweets": int(train["tweet_id"].nunique()),
        "test_rows": len(test), "test_tweets": int(test["tweet_id"].nunique()),
        "test_results": results,
        "best_model": best,
        "best_model_details": describe_best(test, model, column),
        "random_split": random_split_check(df),
    }
    if column != "text":
        raise SystemExit("The best model needs HeavyCleaner. Add it to the dashboard before shipping this model.")
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE, compress=3)
    save_json("metrics.json", metrics)
    draw_charts(metrics)
    print(f"Best: {best}, {results[best]['accuracy']:.1%} on unseen tweets")


if __name__ == "__main__":
    main()
