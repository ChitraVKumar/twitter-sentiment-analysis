# Twitter Sentiment Analysis

**Can a model tell whether a tweet about a brand is negative, neutral or positive, and how far can you trust it?**

This project trains and tests sentiment models on 10,032 tweets about 32 brands and games, and puts the
best one in an interactive dashboard.

**[Read the full report](REPORT.md)** · [See the dashboard code](app.py) · [Open the notebook](preprocessing.ipynb)

![The dashboard explaining a prediction](visualizations/dashboard.png)

## Key results

| | |
|---|---|
| **67.9% accuracy on unseen tweets** | Against 50.5% for VADER, a ready-made sentiment tool, and 36.9% for always guessing the most common class. |
| **86.4% when the model is sure** | On the third of tweets where it is at least 80% confident. The rest can go to a person. |
| **A hidden flaw found and fixed** | The dataset repeats every tweet in six versions. A random split scored 90.4% by recognizing repeats. The same model scores 62.6% on tweets it has not seen. |
| **Less cleaning works better** | Keeping punctuation and common words added 3 to 4 points of accuracy. |
| **1 MB model** | The first version's random forest needed about 225 MB. |

![Accuracy of every model](visualizations/model_comparison.png)

## How it works

1. **Check the data.** Finds the repeated tweets, missing text and rows that cannot be used.
2. **Split fairly.** Keeps all versions of a tweet on the same side, so the test uses only new tweets.
3. **Compare.** Tests VADER, Naive Bayes, logistic regression and a random forest, with two ways of cleaning the text.
4. **Choose.** Picks the winner by cross-validation on the training tweets, then scores it once on the test tweets.
5. **Serve.** A Streamlit dashboard classifies a tweet or a whole CSV file and shows which words drove the answer.

## Run it

You need Python 3.12 or newer. The trained model is included, so the dashboard works straight away.

```bash
git clone https://github.com/ChitraVKumar/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
pip install -r requirements.txt

streamlit run app.py        # open the dashboard
python -m pytest            # run the tests
```

To train the models again, download the data first ([instructions](data/README.md)):

```bash
python setup_nltk.py        # word lists, needed once
python explore_dataset.py   # data checks and the brand chart
python train_ml_models.py   # compares the models, about three minutes
```

## What is in the repository

| Path | Contents |
|---|---|
| `REPORT.md` | Findings, method and limits |
| `app.py` | The dashboard |
| `train_ml_models.py` | Model comparison, testing and charts |
| `explore_dataset.py` | Data checks |
| `src/sentiment.py` | Shared code for loading, splitting, cleaning and scoring |
| `preprocessing.ipynb` | The data problem and the cleaning step, with outputs |
| `models/`, `reports/`, `visualizations/` | The trained model, its results and the charts, written by the scripts |
| `tests/` | Tests for the split, the model and every dashboard page |
| `src/data_collector.py`, `config.py`, `test_api.py` | Optional collection of new tweets. Needs X API keys, see `.env.example` |

## Skills shown

- **Data analysis:** auditing a public dataset, finding a flaw that inflated results, explaining the correction
- **Python:** pandas, scikit-learn pipelines, NLTK, Matplotlib, pytest
- **Machine learning:** text features, grouped cross-validation, confidence analysis, explainable predictions
- **Web development:** a multi-page Streamlit app with Plotly charts, file upload and download
