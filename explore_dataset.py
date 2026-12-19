import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


print("TWITTER ENTITY SENTIMENT ANALYSIS DATASET")


# Load the dataset
print("\nLoading dataset...")
df = pd.read_csv('data/twitter_training.csv', header=None, 
                 names=['tweet_id', 'entity', 'sentiment', 'tweet_text'])

print(f"Loaded {len(df)} tweets")

# Basic info

print("DATASET OVERVIEW")

print(df.info())


print("FIRST 5 ROWS")

print(df.head())

# Sentiment distribution

print("SENTIMENT DISTRIBUTION")

sentiment_counts = df['sentiment'].value_counts()
print(sentiment_counts)
print("\nPercentages:")
print(df['sentiment'].value_counts(normalize=True) * 100)

# Entity distribution

print(" TOP 20 ENTITIES (Brands/Topics)")

top_entities = df['entity'].value_counts().head(20)
print(top_entities)

# Text characteristics

print("TEXT CHARACTERISTICS")

df['text_length'] = df['tweet_text'].str.len()
print(f"Average tweet length: {df['text_length'].mean():.0f} characters")
print(f"Shortest tweet: {df['text_length'].min()} characters")
print(f"Longest tweet: {df['text_length'].max()} characters")

# Sample tweets by sentiment

print("SAMPLE TWEETS BY SENTIMENT")


for sentiment in df['sentiment'].unique()[:4]:  # Show first 4 sentiment types
    print(f"\n{sentiment.upper()} Examples:")
    samples = df[df['sentiment'] == sentiment].head(3)
    for idx, row in samples.iterrows():
        print(f"  • {row['tweet_text'][:100]}...")

# Create visualizations
print("\n Creating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Sentiment Distribution
sentiment_counts.plot(kind='bar', ax=axes[0, 0], color='skyblue', edgecolor='black')
axes[0, 0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Sentiment')
axes[0, 0].set_ylabel('Count')
axes[0, 0].tick_params(axis='x', rotation=45)

# 2. Top 15 Entities
top_entities.head(15).plot(kind='barh', ax=axes[0, 1], color='coral', edgecolor='black')
axes[0, 1].set_title('Top 15 Entities/Brands', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Tweet Count')
axes[0, 1].invert_yaxis()

# 3. Tweet Length Distribution
axes[1, 0].hist(df['text_length'], bins=30, edgecolor='black', color='lightgreen', alpha=0.7)
axes[1, 0].axvline(df['text_length'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["text_length"].mean():.0f}')
axes[1, 0].set_title('Tweet Length Distribution', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Characters')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# 4. Sentiment Pie Chart
sentiment_counts.plot(kind='pie', ax=axes[1, 1], autopct='%1.1f%%', startangle=90)
axes[1, 1].set_title('Sentiment Proportions', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('')

plt.tight_layout()
plt.savefig('data/kaggle_dataset_exploration.png', dpi=300, bbox_inches='tight')
print("Saved visualization: data/kaggle_dataset_exploration.png")

# Save cleaned version
df_clean = df.dropna()
df_clean.to_csv('data/tweets.csv', index=False)
print(f"\nSaved cleaned dataset: data/tweets.csv ({len(df_clean)} tweets)")


print(" EXPLORATION COMPLETE!")

print(f"\nDataset Summary:")
print(f"  Total tweets: {len(df)}")
print(f"  Sentiments: {df['sentiment'].nunique()} types")
print(f"  Entities: {df['entity'].nunique()} brands/topics")
print(f"  Average length: {df['text_length'].mean():.0f} characters")

print("\nFiles created:")
print("  data/kaggle_dataset_exploration.png")
print("  data/tweets.csv (cleaned)")