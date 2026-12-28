"""Shared code for the project: loading the data, splitting it fairly, cleaning text and scoring."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "twitter_training.csv"
MODEL_FILE = ROOT / "models" / "sentiment_model.joblib"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "visualizations"

LABELS = ["Negative", "Neutral", "Positive"]
SEED = 42

# Words (with apostrophes, so "don't" stays whole), runs of ! or ?, and single symbols or emoji.
TOKEN_PATTERN = r"(?u)\b\w[\w']*\b|[!?]+|[^\w\s,.]"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, LIGHT = "#191919", "#666666", "#e6e6e6", "#c9ced6"


# ---------------------------------------------------------------- data

def load_raw(path=DATA_FILE):
    """Read the Kaggle file, which has no header row."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} is missing. See data/README.md for where to download it.")
    return pd.read_csv(path, header=None, names=["tweet_id", "entity", "sentiment", "text"])


def clean(raw):
    """Keep the three sentiment classes and rows with enough text to judge."""
    df = raw.dropna(subset=["text"])
    df = df[df["sentiment"].isin(LABELS)]
    df = df[df["text"].str.count(r"\w+") >= 3]
    df = df.drop_duplicates(["tweet_id", "text"]).reset_index(drop=True)
    df["group"] = tweet_groups(df)
    return df


def tweet_groups(df):
    """Give every version of a tweet the same group number.

    The dataset holds six reworded versions of each tweet under one tweet_id. A few texts also
    appear under more than one tweet_id, and those ids are merged into one group.
    """
    parent = {i: i for i in df["tweet_id"].unique()}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    text = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    for ids in df.groupby(text)["tweet_id"].unique():
        for other in ids[1:]:
            parent[find(other)] = find(ids[0])
    return df["tweet_id"].map(find)


def grouped_split(df):
    """Hold out 20% of tweets. No tweet has versions on both sides."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(folds.split(df, df["sentiment"], df["group"]))
    return df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True)


# ---------------------------------------------------------------- text

class HeavyCleaner:
    """The project's first cleaning recipe: no punctuation, few stop words, lemmatised words.

    Kept so that it can be compared with leaving the text almost as written.
    """

    KEEP = {"not", "no", "nor", "but", "however", "yet", "very", "too", "more", "most", "less",
            "least", "never", "nothing", "nobody", "nowhere", "neither"}

    def __init__(self):
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        self.stop_words = set(stopwords.words("english")) - self.KEEP
        self.lemmatize = WordNetLemmatizer().lemmatize

    def __call__(self, text):
        import emoji

        text = emoji.demojize(text.lower(), delimiters=(" ", " ")).replace("_", " ")
        text = re.sub(r"http\S+|www\.\S+|@\w+", "", text)
        words = re.sub(r"[^a-z0-9\s]", "", text).split()
        words = [self.lemmatize(w) for w in words if w not in self.stop_words]
        return " ".join(w for w in words if len(w) > 2 and not w.isdigit())


# ---------------------------------------------------------------- scoring

def vader_label(compound):
    """VADER's standard thresholds."""
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def score(truth, predicted):
    return {"accuracy": round(float(accuracy_score(truth, predicted)), 4),
            "macro_f1": round(float(f1_score(truth, predicted, average="macro")), 4)}


def accuracy_interval(correct, groups, rounds=1000):
    """95% interval for accuracy, resampling whole tweets because versions are not independent."""
    per_tweet = pd.Series(np.asarray(correct, float)).groupby(np.asarray(groups)).agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(per_tweet), (rounds, len(per_tweet)))
    totals = per_tweet.to_numpy()[picks].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def predict(model, texts):
    """Label and confidence for each text."""
    probabilities = model.predict_proba(["" if pd.isna(t) else str(t) for t in texts])
    best = probabilities.argmax(axis=1)
    return model.classes_[best], probabilities.max(axis=1)


def explain(model, text, label, top=8):
    """How much each word or phrase pushed the model towards the label (positive) or away from it."""
    vectorizer, classifier = model[0], model[-1]
    row = vectorizer.transform([text])
    weights = classifier.coef_[list(classifier.classes_).index(label)]
    pushes = pd.Series(row.data * weights[row.indices],
                       index=vectorizer.get_feature_names_out()[row.indices], dtype=float)
    return pushes.loc[pushes.abs().sort_values(ascending=False).index].head(top)


# ---------------------------------------------------------------- output

def save_json(name, content):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chart_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white", "font.size": 11, "text.color": INK,
        "font.family": ["Inter", "DejaVu Sans"] if _has_inter() else ["DejaVu Sans"],
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titlepad": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.2,
    })
    return plt


def _has_inter():
    from matplotlib import font_manager

    return any(f.name == "Inter" for f in font_manager.fontManager.ttflist)
