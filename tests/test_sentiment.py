"""Checks for the data rules, the split and the saved model. They do not need the Kaggle file."""

import json

import joblib
import pandas as pd
import pytest

from src.sentiment import (LABELS, MODEL_FILE, REPORTS, accuracy_interval, clean, explain, grouped_split, predict,
                           tweet_groups, vader_label)


@pytest.fixture
def raw():
    rows = [(i, "Brand", LABELS[i % 3], f"tweet number {i} version {v}") for i in range(60) for v in range(6)]
    return pd.DataFrame(rows, columns=["tweet_id", "entity", "sentiment", "text"])


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_FILE)


def test_clean_drops_unusable_rows(raw):
    extra = pd.DataFrame([(900, "B", "Irrelevant", "not about the brand"), (901, "B", "Positive", None),
                          (902, "B", "Positive", "too short"), (0, "Brand", "Negative", "tweet number 0 version 0")],
                         columns=raw.columns)
    assert len(clean(pd.concat([raw, extra]))) == len(raw)


def test_no_tweet_is_on_both_sides(raw):
    train, test = grouped_split(clean(raw))
    assert not set(train["tweet_id"]) & set(test["tweet_id"])
    assert len(train) + len(test) == len(raw)
    assert 0.15 < len(test) / len(raw) < 0.25


def test_ids_sharing_a_text_are_grouped():
    df = pd.DataFrame({"tweet_id": [1, 1, 2, 2, 3, 4],
                       "text": ["a b c", "Same text here!", "same text here", "d e f", "D, e f", "g h i"]})
    groups = tweet_groups(df)
    assert groups[:5].nunique() == 1
    assert groups[5] != groups[0]


def test_vader_thresholds():
    assert [vader_label(c) for c in (-0.05, -0.04, 0.04, 0.05)] == ["Negative", "Neutral", "Neutral", "Positive"]


def test_accuracy_interval_contains_accuracy():
    low, high = accuracy_interval([1, 1, 0, 1] * 50, [i // 4 for i in range(200)])
    assert low <= 0.75 <= high


def test_saved_model_reads_clear_tweets(model):
    labels, confidence = predict(model, ["I love this game, best game ever!", "Worst service ever, fix your game", None])
    assert list(labels[:2]) == ["Positive", "Negative"]
    assert ((confidence > 0) & (confidence <= 1)).all()


def test_explanation_names_the_word(model):
    assert explain(model, "I love this", "Positive")["love"] > 0
    assert explain(model, "", "Positive").empty


def test_saved_results_are_consistent():
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    results = metrics["test_results"]
    tuned = {n: r["cv_accuracy"] for n, r in results.items() if "cv_accuracy" in r}
    assert metrics["best_model"] == max(tuned, key=tuned.get)
    matrix = metrics["best_model_details"]["confusion_matrix"]["rows_are_true"]
    correct = sum(matrix[i][i] for i in range(3))
    assert correct / metrics["test_rows"] == pytest.approx(results[metrics["best_model"]]["accuracy"], abs=1e-4)
