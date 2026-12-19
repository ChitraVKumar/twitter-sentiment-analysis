# Twitter Sentiment Analysis

**Classifying the sentiment of ~55,700 tweets, from a 49% rule-based baseline to a 91.7% machine-learning model, with a Streamlit dashboard to explore the results.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-154F5B)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## The question

Brands get thousands of mentions a day. Reading them by hand doesn't scale, so the goal was to sort each tweet into **Positive, Negative or Neutral** automatically, and find out how much a trained model beats an off-the-shelf sentiment lexicon.

## Results

| Model | Accuracy | Training time |
|---|---|---|
| VADER (rule-based baseline) | 48.9% | none |
| Naive Bayes | 75.7% | 0.1 s |
| Logistic Regression | 80.5% | 2.4 s |
| **Random Forest** | **91.7%** | 30 s |

Accuracy is measured on a held-out 20% test set (11,134 tweets, stratified by class).

![Model comparison: accuracy, training time, confusion matrix and per-class accuracy](data/ml_models_comparison.png)

**What the numbers say**
- **VADER struggles with Neutral tweets** (17% correct). Gaming and brand tweets use slang and sarcasm that a general-purpose lexicon misreads.
- **Random Forest is accurate across all three classes:** 94.3% Negative, 89.2% Neutral, 91.2% Positive.
- **There's a trade-off.** Random Forest takes 12× longer to train than Logistic Regression and produces a much larger model file (~225 MB vs 0.2 MB).

<details>
<summary>VADER baseline results</summary>

![VADER confusion matrix, prediction distribution, score distribution and per-class accuracy](data/vader_results.png)
</details>

<details>
<summary>Dataset exploration</summary>

![Dataset exploration charts](data/kaggle_dataset_exploration.png)
</details>

## How it works

```
twitter_training.csv  ──▶  explore_dataset.py   ──▶  tweets.csv
                           (load, clean, EDA)
tweets.csv            ──▶  preprocessing.ipynb  ──▶  tweets_preprocessed.csv
                           (lower-case, tokenise, remove stop words, lemmatise)
tweets_preprocessed   ──▶  vader_sentiment.py       (rule-based baseline)
                      ──▶  train_ml_models.py       (TF-IDF, 10,000 features → NB / LR / RF)
models/*.pkl          ──▶  app.py                   (Streamlit dashboard)
```

## Dashboard

`app.py` is a Streamlit app with five pages (Home, Predict, Model Comparison, Dataset Insights, About). It can:
- predict the sentiment of any tweet you type, with a choice of Random Forest, Logistic Regression, Naive Bayes or VADER
- analyse a whole CSV file you upload, row by row
- show model comparisons, sentiment distributions and word clouds by sentiment

## Run it yourself

```bash
# 1. Set up
git clone https://github.com/ChitraVKumar/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
python -m venv venv && venv\Scripts\activate      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python setup_nltk.py

# 2. Get the data
#    Download twitter_training.csv and twitter_validation.csv from Kaggle:
#    https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis
#    and put them in the data/ folder.

# 3. Run the pipeline
python explore_dataset.py
jupyter nbconvert --to notebook --execute preprocessing.ipynb
python vader_sentiment.py
python train_ml_models.py

# 4. Launch the dashboard
streamlit run app.py
```

Live tweet collection (`src/data_collector.py`) needs X/Twitter API keys: copy `.env.example` to `.env` and fill it in. The rest of the project runs without them.

## Project structure

| Path | Purpose |
|---|---|
| `explore_dataset.py` | Load the Kaggle data, clean it, produce EDA charts |
| `preprocessing.ipynb` | Text cleaning: tokenising, stop words, lemmatisation |
| `vader_sentiment.py` | Rule-based baseline with VADER |
| `train_ml_models.py` | TF-IDF features and three classifiers, with evaluation |
| `app.py` | Streamlit dashboard |
| `src/data_collector.py`, `config.py`, `test_api.py` | Optional live collection from the X API |
| `data/` | Result charts and summary (raw CSVs are downloaded, not committed) |

## Next steps

- Deploy the dashboard to Streamlit Community Cloud with a lighter model, so anyone can try it in the browser
- Split train and test by tweet ID: the dataset includes several variants of the same tweet, so a grouped split gives a stricter estimate
- Try a transformer model (e.g. a fine-tuned DistilBERT) against the Random Forest

## Tools

Python · pandas · NumPy · NLTK · VADER · scikit-learn · Matplotlib · Seaborn · Plotly · Streamlit
