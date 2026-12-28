"""Download the word lists used by the heavy cleaning recipe. Run once before training."""

import nltk

for package in ("stopwords", "wordnet", "omw-1.4"):
    if not nltk.download(package, quiet=True):
        raise SystemExit(f"Could not download '{package}'. Check your connection and try again.")
print("NLTK data is ready.")
