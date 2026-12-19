import nltk

print("Downloading NLTK data...")

packages = [
    'punkt',
    'stopwords',
    'wordnet',
    'omw-1.4',
    'averaged_perceptron_tagger'
]

for package in packages:
    print(f"  Downloading {package}...")
    nltk.download(package, quiet=True)

print("NLTK data downloaded successfully!")