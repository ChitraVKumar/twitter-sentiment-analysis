import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib
import time


print(" MACHINE LEARNING SENTIMENT CLASSIFICATION")


# Load data
print("\n Loading preprocessed data...")
df = pd.read_csv('data/tweets_preprocessed.csv')

# Remove 'Irrelevant' for training
df = df[df['sentiment'] != 'Irrelevant'].copy()
print(f" Loaded {len(df)} tweets (3 classes: Positive, Negative, Neutral)")

# Prepare data
print("\n Preparing data...")
X = df['processed_text']
y = df['sentiment']

print(f"   Features (X): {len(X)} tweets")
print(f"   Labels (y): {y.value_counts().to_dict()}")

# Train-test split
print("\n Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training set: {len(X_train)} tweets")
print(f"   Test set: {len(X_test)} tweets")

# TF-IDF Vectorization
print("\n Converting text to TF-IDF features...")
print("   This may take 1-2 minutes...")

vectorizer = TfidfVectorizer(
    max_features=10000,      # Top 10,000 words
    ngram_range=(1, 2),      # Unigrams and bigrams
    min_df=2,                # Word must appear at least 2 times
    max_df=0.9               # Ignore words in >90% of documents
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f" TF-IDF matrix shape: {X_train_tfidf.shape}")
print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")

# Save vectorizer
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
print(" Saved: models/tfidf_vectorizer.pkl")

# Train models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Naive Bayes': MultinomialNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

results = {}

for model_name, model in models.items():
    
    print(f" Training {model_name}...")

    
    start_time = time.time()
    
    # Train
    model.fit(X_train_tfidf, y_train)
    
    # Predict
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    training_time = time.time() - start_time
    
    print(f" Training complete in {training_time:.2f} seconds")
    print(f" Accuracy: {accuracy*100:.2f}%")
    
    # Store results
    results[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'predictions': y_pred,
        'training_time': training_time
    }
    
    # Classification report
    print(f"\n Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model
    model_filename = f"models/{model_name.lower().replace(' ', '_')}.pkl"
    joblib.dump(model, model_filename)
    print(f" Saved: {model_filename}")

# Compare models

print("MODEL COMPARISON")


comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy (%)': [results[m]['accuracy']*100 for m in results.keys()],
    'Training Time (s)': [results[m]['training_time'] for m in results.keys()]
})

print(comparison_df.to_string(index=False))

best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_accuracy = results[best_model_name]['accuracy']

print(f"\n Best Model: {best_model_name}")
print(f"   Accuracy: {best_accuracy*100:.2f}%")

# Visualizations
print("\n Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Model Comparison - Accuracy
models_list = list(results.keys())
accuracies = [results[m]['accuracy']*100 for m in models_list]

axes[0, 0].bar(range(len(models_list)), accuracies, color=['#3498db', '#e74c3c', '#2ecc71'],
              edgecolor='black')
axes[0, 0].set_xticks(range(len(models_list)))
axes[0, 0].set_xticklabels(models_list, rotation=45, ha='right')
axes[0, 0].set_ylabel('Accuracy (%)')
axes[0, 0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0, 0].set_ylim(0, 100)
for i, v in enumerate(accuracies):
    axes[0, 0].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

# 2. Training Time Comparison
times = [results[m]['training_time'] for m in models_list]

axes[0, 1].bar(range(len(models_list)), times, color=['#3498db', '#e74c3c', '#2ecc71'],
              edgecolor='black')
axes[0, 1].set_xticks(range(len(models_list)))
axes[0, 1].set_xticklabels(models_list, rotation=45, ha='right')
axes[0, 1].set_ylabel('Time (seconds)')
axes[0, 1].set_title('Training Time Comparison', fontsize=14, fontweight='bold')

# 3. Confusion Matrix (Best Model)
cm = confusion_matrix(y_test, results[best_model_name]['predictions'],
                     labels=['Negative', 'Neutral', 'Positive'])

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
           xticklabels=['Negative', 'Neutral', 'Positive'],
           yticklabels=['Negative', 'Neutral', 'Positive'],
           ax=axes[1, 0])
axes[1, 0].set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('True Label')
axes[1, 0].set_xlabel('Predicted Label')

# 4. Class-wise Accuracy (Best Model)
class_accuracies = []
for sentiment in ['Negative', 'Neutral', 'Positive']:
    mask = y_test == sentiment
    correct = (y_test[mask] == results[best_model_name]['predictions'][mask]).sum()
    acc = (correct / mask.sum()) * 100
    class_accuracies.append(acc)

axes[1, 1].bar(['Negative', 'Neutral', 'Positive'], class_accuracies,
              color=['#E74C3C', '#95A5A6', '#2ECC71'], edgecolor='black')
axes[1, 1].set_title(f'Per-Class Accuracy - {best_model_name}', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Accuracy (%)')
axes[1, 1].set_ylim(0, 100)
for i, v in enumerate(class_accuracies):
    axes[1, 1].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('data/ml_models_comparison.png', dpi=300, bbox_inches='tight')
print(" Saved: data/ml_models_comparison.png")

# Save results summary
results_summary = pd.DataFrame({
    'Model': models_list,
    'Accuracy': [results[m]['accuracy'] for m in models_list],
    'Training_Time': [results[m]['training_time'] for m in models_list]
})
results_summary.to_csv('data/ml_results_summary.csv', index=False)
print(" Saved: data/ml_results_summary.csv")


print(" MACHINE LEARNING TRAINING COMPLETE!")

print(f"\n Best Model: {best_model_name} ({best_accuracy*100:.2f}% accuracy)")
