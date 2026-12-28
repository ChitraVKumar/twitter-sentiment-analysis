"""Dashboard for the sentiment model. Run: streamlit run app.py

It needs only the files in this repository: the trained model and the saved results.
"""

import json

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.sentiment import BLUE, INK, LABELS, LIGHT, MODEL_FILE, ORANGE, REPORTS, explain, predict, vader_label

COLORS = dict(zip(LABELS, [ORANGE, LIGHT, BLUE]))
FACES = dict(zip(LABELS, ["😞", "😐", "😊"]))
MAX_ROWS = 20_000
EXAMPLES = {
    "Happy customer": "I love this new headset, best purchase I've made all year! 😍",
    "Unhappy customer": "Worst customer service ever. Why can't they just fix the servers?",
    "News": "The new update is available for download from Tuesday.",
    "Sarcasm": "Oh great, another update that deletes my saved games. Thanks a lot.",
}

st.set_page_config(page_title="Tweet sentiment", page_icon="💬", layout="wide")


@st.cache_resource
def load():
    read = lambda name: json.loads((REPORTS / name).read_text(encoding="utf-8"))
    return joblib.load(MODEL_FILE), SentimentIntensityAnalyzer(), read("metrics.json"), read("dataset_summary.json")


def tidy(fig, height):
    fig.update_layout(height=height, margin=dict(l=0, r=50, t=10, b=0), plot_bgcolor="white",
                      font=dict(color=INK, size=14), legend=dict(orientation="h", y=1.08, x=0, traceorder="normal"))
    fig.update_yaxes(title=None, ticksuffix="  ")
    fig.update_xaxes(title=None, showgrid=False, zeroline=False)
    return fig


def bars(names, values, colors, texts, hover, height):
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors, text=texts,
                           textposition="outside", cliponaxis=False, hovertemplate=hover))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    return tidy(fig, height)


def results_page():
    results, best = metrics["test_results"], metrics["best_model"]
    details = metrics["best_model_details"]
    sure = details["by_confidence"][-1]
    st.title("How do people feel about a brand?")
    st.write(f"A model that reads a tweet and decides whether it is negative, neutral or positive. "
             f"It learned from {metrics['train_tweets']:,} tweets about {summary['brands']} brands and games, "
             f"and was tested on {metrics['test_tweets']:,} others.")
    a, b, c = st.columns(3)
    a.metric("Accuracy on unseen tweets", f"{results[best]['accuracy']:.1%}")
    b.metric("VADER, a ready-made tool", f"{results['VADER, light cleaning']['accuracy']:.1%}")
    c.metric(f"Accuracy when {sure['at_least']:.0%} sure or more", f"{sure['accuracy']:.1%}",
             help=f"This covers {sure['share_of_rows']:.0%} of the test rows.")

    st.subheader("Every model on the same test")
    order = sorted(results, key=lambda n: results[n]["accuracy"], reverse=True)
    values = [results[n]["accuracy"] for n in order]
    st.plotly_chart(bars(order, values, [BLUE if n == best else LIGHT for n in order],
                         [f"{v:.1%}" for v in values], "%{y}: %{x:.1%}<extra></extra>", 360))
    st.caption("Light cleaning keeps the tweet almost as written. Heavy cleaning removes punctuation and common words.")

    st.subheader("Why the test method matters")
    forest = "Random forest, heavy cleaning"
    st.write(f"The dataset has six reworded versions of every tweet. In a random split, versions of the same tweet "
             f"land in both training and test data, and the random forest scores "
             f"**{metrics['random_split'][forest]['accuracy']:.1%}** by recognising them. With whole tweets "
             f"held out, the same model scores **{results[forest]['accuracy']:.1%}**. Every figure above uses "
             f"the second method.")


def tweet_page():
    st.title("Try a tweet")
    st.session_state.setdefault("tweet", EXAMPLES["Happy customer"])
    for column, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        if column.button(name, width="stretch"):
            st.session_state["tweet"] = example
    text = st.text_area("Write or paste a tweet", key="tweet", height=100, max_chars=1000)
    if not text.strip():
        st.info("Write something above to see a result.")
        return

    labels, confidence = predict(model, [text])
    label = labels[0]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader(f"{FACES[label]} {label}")
        chances = dict(zip(model.classes_, model.predict_proba([text])[0]))
        st.plotly_chart(bars(LABELS, [chances[s] for s in LABELS], [COLORS[s] for s in LABELS],
                             [f"{chances[s]:.0%}" for s in LABELS], "%{y}: %{x:.1%}<extra></extra>", 200))
        if confidence[0] < 0.5:
            st.warning("The model is not sure about this one. A person should check it.")
        st.caption(f"VADER, the ready-made tool, says: "
                   f"{vader_label(vader.polarity_scores(text)['compound'])}.")
    with right:
        st.subheader("What the model noticed")
        pushes = explain(model, text, label)
        if pushes.empty:
            st.write("None of these words were in the training data.")
        else:
            fig = bars([f"“{w}”" for w in pushes.index], pushes.round(2).tolist(),
                       [BLUE if v > 0 else LIGHT for v in pushes], [f"{v:+.2f}" for v in pushes],
                       "%{y}: %{x:+.2f}<extra></extra>", 60 + 34 * len(pushes))
            room = 0.25 * (max(pushes.max(), 0) - min(pushes.min(), 0))
            fig.update_xaxes(range=[min(pushes.min() - room, 0), max(pushes.max() + room, 0)])
            st.plotly_chart(fig)
            st.caption(f"Blue words pushed towards {label.lower()}. Gray words pushed away from it.")


def file_page():
    st.title("Analyze a file")
    st.write("Upload a CSV with one tweet, review or comment per row.")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return
    try:
        table = pd.read_csv(upload)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error("This file could not be read. Save it as a CSV in UTF-8 and try again.")
        return
    if table.empty:
        st.error("This file has no rows.")
        return
    if len(table) > MAX_ROWS:
        st.warning(f"Only the first {MAX_ROWS:,} of {len(table):,} rows are used.")
        table = table.head(MAX_ROWS)

    columns = list(table.columns)
    guess = next((i for i, c in enumerate(columns) if str(c).lower() in ("text", "tweet", "tweet_text", "review")), 0)
    column = st.selectbox("Which column holds the text?", columns, index=guess)
    labels, confidence = predict(model, table[column])
    result = table.assign(sentiment_prediction=labels, confidence=confidence.round(3))
    blank = table[column].isna() | (table[column].astype(str).str.strip() == "")
    result.loc[blank, ["sentiment_prediction", "confidence"]] = [None, None]

    counts = result["sentiment_prediction"].value_counts().reindex(LABELS, fill_value=0)
    total = max(int(counts.sum()), 1)
    for box, name in zip(st.columns(3), LABELS):
        box.metric(f"{FACES[name]} {name}", f"{counts[name] / total:.0%}", help=f"{counts[name]:,} rows")
    if blank.any():
        st.caption(f"{blank.sum():,} blank rows were skipped.")
    st.dataframe(result, hide_index=True)
    st.download_button("Download results", result.to_csv(index=False).encode("utf-8"), "sentiment_results.csv",
                       "text/csv", type="primary")


def brands_page():
    st.title("Sentiment by brand")
    st.write(f"How the {summary['tweets_used']:,} tweets are labeled in the dataset.")
    table = pd.DataFrame(summary["brand_sentiment"]).T[LABELS]
    chosen = st.multiselect("Brands", sorted(table.index, key=str.lower), placeholder="All brands")
    if chosen:
        table = table.loc[chosen]
    share = table.div(table.sum(axis=1), axis=0)
    share = share.loc[(share["Negative"] - share["Positive"]).sort_values(ascending=False).index]
    fig = go.Figure([go.Bar(name=s, y=share.index, x=share[s], orientation="h", marker_color=COLORS[s],
                            marker_line=dict(color="white", width=1.5),
                            hovertemplate="%{y}, " + s.lower() + ": %{x:.0%}<extra></extra>") for s in LABELS])
    fig.update_layout(barmode="stack")
    tidy(fig, 130 + 24 * len(share)).update_layout(legend=dict(y=1.0, yanchor="bottom"), margin=dict(t=40))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig)
    with st.expander("Show the numbers"):
        st.dataframe(table.loc[share.index])


def about_page():
    st.title("About this project")
    st.markdown(f"""
**Data.** The Twitter Entity Sentiment Analysis dataset from Kaggle: {summary['rows']:,} rows, which are
{summary['tweets']:,} tweets in six versions each. Tweets labeled "Irrelevant" are left out.

**Model.** TF-IDF turns words and word pairs into numbers, and logistic regression weighs them.

**Limits.** The model reads English tweets, mostly about video games. It gets about one in three wrong
overall, does worst on neutral tweets, and can miss sarcasm.

**Developer.** Deekshita, Final Year Computer Science Project, University of Leicester

[Report and code on GitHub](https://github.com/ChitraVKumar/twitter-sentiment-analysis)
""")


if not MODEL_FILE.exists():
    st.error("The trained model is missing. Run `python train_ml_models.py` to create it.")
    st.stop()
model, vader, metrics, summary = load()
PAGES = {"Results": results_page, "Try a tweet": tweet_page, "Analyze a file": file_page,
         "Brands": brands_page, "About": about_page}
PAGES[st.sidebar.radio("Tweet sentiment", PAGES)]()
