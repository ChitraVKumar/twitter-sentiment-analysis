import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np


print("VADER SENTIMENT ANALYSIS")


# Load preprocessed data
print("\n Loading preprocessed tweets...")
df = pd.read_csv('data/tweets_preprocessed.csv')
print(f" Loaded {len(df)} tweets")

# Initialize VADER
print("\n Initializing VADER analyzer...")
vader = SentimentIntensityAnalyzer()

# Function to get VADER sentiment
def get_vader_sentiment(text):
    """
    Get sentiment using VADER
    Returns: 'Positive', 'Negative', 'Neutral'
    """
    scores = vader.polarity_scores(text)
    compound = scores['compound']
    
    # VADER thresholds
    if compound >= 0.05:
        return 'Positive'
    elif compound <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

# Analyze all tweets
print("\n Analyzing all tweets with VADER...")
print("This will take ~30 seconds...")

df['vader_sentiment'] = df['processed_text'].apply(get_vader_sentiment)
df['vader_scores'] = df['processed_text'].apply(lambda x: vader.polarity_scores(x)['compound'])

print(" Analysis complete!")

# Filter for comparable sentiments (ignore 'Irrelevant')
df_eval = df[df['sentiment'] != 'Irrelevant'].copy()


print(" RESULTS")


print(f"\nTotal analyzed: {len(df_eval)} tweets")
print(f"\nVADER Predictions:")
print(df_eval['vader_sentiment'].value_counts())

print(f"\n True Labels:")
print(df_eval['sentiment'].value_counts())

# Calculate accuracy
accuracy = accuracy_score(df_eval['sentiment'], df_eval['vader_sentiment'])
print(f"\n Overall Accuracy: {accuracy*100:.2f}%")

# Detailed classification report

print(" CLASSIFICATION REPORT")

print(classification_report(df_eval['sentiment'], df_eval['vader_sentiment'], 
                           target_names=['Negative', 'Neutral', 'Positive']))

# Confusion Matrix

print("CONFUSION MATRIX")


cm = confusion_matrix(df_eval['sentiment'], df_eval['vader_sentiment'], 
                     labels=['Negative', 'Neutral', 'Positive'])
print("\nTrue \\ Predicted | Negative | Neutral | Positive")
print("-"*50)
for i, label in enumerate(['Negative', 'Neutral', 'Positive']):
    print(f"{label:15} | {cm[i][0]:8} | {cm[i][1]:7} | {cm[i][2]:8}")

# Examples of predictions

print("SAMPLE PREDICTIONS")


for true_label in ['Positive', 'Negative', 'Neutral']:
    print(f"\n{true_label.upper()} Examples:")
    samples = df_eval[df_eval['sentiment'] == true_label].head(3)
    
    for i, (idx, row) in enumerate(samples.iterrows(), 1):
        prediction = row['vader_sentiment']
        score = row['vader_scores']
        correct = "✓" if prediction == true_label else "✗"
        
        print(f"\n{i}. {correct} True: {true_label} | Predicted: {prediction} | Score: {score:.3f}")
        print(f"   Text: {row['processed_text'][:100]}...")

# Visualizations
print("\n Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Confusion Matrix Heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['Negative', 'Neutral', 'Positive'],
           yticklabels=['Negative', 'Neutral', 'Positive'],
           ax=axes[0, 0])
axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('True Label')
axes[0, 0].set_xlabel('Predicted Label')

# 2. Prediction Distribution
df_eval['vader_sentiment'].value_counts().plot(kind='bar', ax=axes[0, 1], 
                                               color='skyblue', edgecolor='black')
axes[0, 1].set_title('VADER Predictions Distribution', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Sentiment')
axes[0, 1].set_ylabel('Count')
axes[0, 1].tick_params(axis='x', rotation=45)

# 3. Sentiment Score Distribution
axes[1, 0].hist(df_eval['vader_scores'], bins=30, edgecolor='black', 
               color='lightgreen', alpha=0.7)
axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='Neutral threshold')
axes[1, 0].set_title('VADER Score Distribution', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Compound Score')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# 4. Accuracy by Sentiment
correct_by_sentiment = []
for sentiment in ['Negative', 'Neutral', 'Positive']:
    subset = df_eval[df_eval['sentiment'] == sentiment]
    correct = (subset['sentiment'] == subset['vader_sentiment']).sum()
    accuracy_pct = (correct / len(subset)) * 100
    correct_by_sentiment.append(accuracy_pct)

axes[1, 1].bar(['Negative', 'Neutral', 'Positive'], correct_by_sentiment, 
              color=['#E74C3C', '#95A5A6', '#2ECC71'], edgecolor='black')
axes[1, 1].set_title('Accuracy by Sentiment Class', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Accuracy (%)')
axes[1, 1].set_ylim(0, 100)
for i, v in enumerate(correct_by_sentiment):
    axes[1, 1].text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('data/vader_results.png', dpi=300, bbox_inches='tight')
print(" Saved: data/vader_results.png")

# Save results
df_eval.to_csv('data/tweets_with_vader.csv', index=False)
print(" Saved: data/tweets_with_vader.csv")

# Summary statistics

print(" SUMMARY STATISTICS")


print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
print(f"\nPer-class accuracy:")
for i, sentiment in enumerate(['Negative', 'Neutral', 'Positive']):
    print(f"  {sentiment}: {correct_by_sentiment[i]:.2f}%")

print(f"\nBest performing: {['Negative', 'Neutral', 'Positive'][np.argmax(correct_by_sentiment)]}")
print(f"Worst performing: {['Negative', 'Neutral', 'Positive'][np.argmin(correct_by_sentiment)]}")


print(" VADER BASELINE COMPLETE!")

print("\n Baseline accuracy: {:.2f}%".format(accuracy*100))
print("Next: Train Machine Learning models to improve accuracy!")