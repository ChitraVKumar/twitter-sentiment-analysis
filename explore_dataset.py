"""Step 1. Check what is in the dataset. Writes reports/dataset_summary.json and a chart.

Run: python explore_dataset.py
"""

from src.sentiment import BLUE, CHARTS, INK, LABELS, LIGHT, ORANGE, chart_style, clean, load_raw, save_json


def summarise(raw, df):
    versions = raw.groupby("tweet_id").size()
    return {
        "rows": len(raw),
        "tweets": int(raw["tweet_id"].nunique()),
        "versions_per_tweet": [int(versions.min()), int(versions.max())],
        "brands": int(raw["entity"].nunique()),
        "missing_text": int(raw["text"].isna().sum()),
        "irrelevant_rows": int((raw["sentiment"] == "Irrelevant").sum()),
        "rows_used": len(df),
        "tweets_used": int(df["tweet_id"].nunique()),
        "median_words": int(df["text"].str.split().str.len().median()),
        "sentiment": {s: int(n) for s, n in df["sentiment"].value_counts()[LABELS].items()},
        "brand_sentiment": {
            brand: {s: int(row[s]) for s in LABELS}
            for brand, row in df.groupby(["entity", "sentiment"])["tweet_id"].nunique()
                                .unstack(fill_value=0).iterrows()
        },
    }


def brand_chart(summary):
    """Share of tweets per brand in each class."""
    plt = chart_style()
    rows = []
    for brand, counts in summary["brand_sentiment"].items():
        total = sum(counts.values())
        rows.append((brand, *(100 * counts[s] / total for s in LABELS)))
    rows.sort(key=lambda r: r[1] - r[3], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 10))
    names, left = [r[0] for r in rows], [0] * len(rows)
    for i, (label, color) in enumerate(zip(LABELS, [ORANGE, LIGHT, BLUE]), start=1):
        widths = [r[i] for r in rows]
        ax.barh(names, widths, left=left, height=0.7, color=color, edgecolor="white", linewidth=1.5, label=label)
        left = [a + b for a, b in zip(left, widths)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.margins(y=0.01)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.set_title("Share of each brand's tweets by sentiment, most negative first", pad=32)
    ax.legend(ncols=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    fig.savefig(CHARTS / "brand_sentiment.png")
    plt.close(fig)


def main():
    raw = load_raw()
    summary = summarise(raw, clean(raw))
    save_json("dataset_summary.json", summary)
    brand_chart(summary)
    for key, value in summary.items():
        if key != "brand_sentiment":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
