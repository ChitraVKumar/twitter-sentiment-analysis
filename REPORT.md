# How well can a model read the mood of a tweet?

A study of tweets about 32 brands and games, and of how to measure a model honestly.

## Summary

Brands get more mentions than anyone can read. I trained models to sort tweets into negative, neutral
and positive, and compared them with a ready-made tool. My first version reported 91.7% accuracy. When I
checked why, I found that the dataset repeats every tweet in six versions, so the model was being tested
on tweets it had almost already seen. I rebuilt the test and then improved the model.

- **The best model gets 67.9% of unseen tweets right**, against 50.5% for the ready-made tool VADER.
- **It knows when it is unsure.** On the third of tweets where it is at least 80% confident, it is right 86.4% of the time.
- **Simple beat complex.** Logistic regression on lightly cleaned text beat a random forest, with a model file of 1 MB.
- **Neutral tweets are the hard part.** The model gets 56% of them right.

## 1. The problem with 91.7%

The file has 74,682 rows, but only 12,447 different tweets. Each one appears six times with small changes
in wording and the same label:

- "im getting on borderlands and i will murder you all ,"
- "im getting on borderlands and i will kill you all,"
- "im getting on borderlands 2 and i will murder you me all,"

Splitting the rows at random puts versions of the same tweet in both training and test data. This happened
to 99.5% of the test rows. The model can then score well by recognizing a tweet instead of understanding it.

The fix is to keep all versions of a tweet on the same side. A few texts also appear under several tweet ids, and I
grouped those too. The same models then score much lower:

![The same models tested two ways](visualizations/split_comparison.png)

The random forest falls furthest, from 90.4% to 62.6%, because it is the best of the three at memorizing.
It went from first place to last. The old test had not only given a wrong score, it had picked the wrong model.

*The 90.4% differs slightly from the original 91.7% because exact duplicates are now removed first. With the original
steps, I got 91.6%.*

## 2. Preparing the data

| Step | Rows left |
|---|---|
| Original file | 74,682 |
| Leave out rows with no text, and tweets labeled "Irrelevant" | 61,121 |
| Leave out rows with fewer than three words, and exact copies within a tweet | 55,940 |

The 55,940 rows come from 10,032 tweets. I trained on 8,044 of them and kept 1,988 for the final test.

## 3. Comparing models

I compared two ways to prepare the text:

- **Heavy cleaning**, from my first version, removes punctuation, numbers and common words, and reduces words to their base form.
- **Light cleaning** leaves the text almost as written, including emoji, "!" and words such as "why" and "this".

| Model | Text cleaning | Cross-validation | Unseen tweets |
|---|---|---|---|
| Most common class | | | 36.9% |
| VADER | heavy | | 49.6% |
| VADER | light | | 50.5% |
| Random forest | heavy | 61.4% | 62.6% |
| Logistic regression | heavy | 62.5% | 63.6% |
| Naive Bayes | heavy | 61.9% | 63.9% |
| Naive Bayes | light | 65.8% | 67.1% |
| **Logistic regression** | **light** | **66.2%** | **67.9%** |

I chose the winner by cross-validation on the training tweets. The test tweets played no part in the choice.
Allowing for chance in which tweets were picked for testing, the accuracy is between 65.9% and 69.7% (95% interval).

Light cleaning helped more than changing the model did. "I'm not happy with this update, why would you do
that?!" becomes "not happy update would" after heavy cleaning, and the frustration in "why" and "?!" is gone.

## 4. Where it works and where it does not

![Where each kind of tweet ends up](visualizations/confusion_matrix.png)

The model finds 75% of negative tweets and 71% of positive ones, but only 56% of neutral ones. Neutral
tweets often use emotional words without giving an opinion about the brand.

Some mistakes come from the labels. "SO HAPPY ABOUT THIS ." is labeled negative in the dataset, so no model
can be expected to reach 100%.

**Confidence makes it useful.** The model gives a probability with each answer, and its accuracy rises with it:

![Accuracy by confidence](visualizations/confidence.png)

A team could accept the confident answers automatically and read only the rest.

## 5. What the tweets say about brands

![Sentiment by brand](visualizations/brand_sentiment.png)

In this dataset, the yearly sports games Madden NFL, NBA 2K and FIFA have the largest share of negative
tweets. Assassin's Creed has the most positive ones. These shares describe the tweets chosen for the
dataset. They do not measure public opinion.

## 6. The dashboard

The Streamlit app needs no data download, because the trained model is in the repository. It can:

- classify any text and show which words pushed the answer each way
- process a CSV file and return it with a label and confidence for every row
- compare the models and brands with interactive charts

![The dashboard](visualizations/dashboard.png)

## 7. Limits and next steps

- **One in three answers is wrong.** The model suits spotting trends and sorting messages, not judging a single tweet.
- **Mostly gaming tweets, in English.** Accuracy on other topics is untested.
- **Words without context.** The model counts words and pairs, so it can miss sarcasm. A language model such as DistilBERT reads whole sentences and is the most promising next step.

## 8. How I built it

| Step | Tools |
|---|---|
| Audit the data and group repeated tweets | pandas |
| Turn text into features | scikit-learn TF-IDF, NLTK |
| Compare models without leaking test tweets | scikit-learn pipelines, grouped cross-validation |
| Measure uncertainty | bootstrap resampling by tweet, confidence levels |
| Build the dashboard | Streamlit, Plotly |
| Check the split, the model and every page | pytest |

`train_ml_models.py` produces the model results and writes them to [`reports/metrics.json`](reports/metrics.json).
See [data/README.md](data/README.md) for the exact data file.
