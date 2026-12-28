# Data

The project uses the **Twitter Entity Sentiment Analysis** dataset from Kaggle:
<https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis>

Download `twitter_training.csv` and put it in this folder. It is not stored in this repository.

| | |
|---|---|
| Size | 10,325,088 bytes, 74,682 rows |
| SHA-256 | `68ebaee4f44bda5de49b96b5e5630184f1af894970b994aa6bb0aa5e1dbfe9a0` |
| Columns (no header row) | tweet id, brand, sentiment, text |

Kaggle also offers `twitter_validation.csv` with 1,000 rows. The project does not use it, because every
tweet id in it is also in the training file, and 52% of its rows have exactly the same text as a training row.
