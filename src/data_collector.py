"""
Data Collection Module
Collects tweets from Twitter API
"""

import tweepy
import pandas as pd
from datetime import datetime
import time
import sys
import os

# Add parent directory to path so we can import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TweetCollector: 
    """
    Collects tweets using Twitter API v2
    """
    
    def __init__(self):
        """Initialize with API credentials"""
        self.client = tweepy.Client(
            bearer_token=config.BEARER_TOKEN,
            consumer_key=config.API_KEY,
            consumer_secret=config.API_SECRET,
            access_token=config.ACCESS_TOKEN,
            access_token_secret=config.ACCESS_SECRET,
            wait_on_rate_limit=True
        )
        print(" Authenticated with Twitter API")
    
    def collect_tweets(self, query, max_results=100, lang='en'):
        """
        Collect recent tweets based on search query
        
        Args:
            query (str): Search query (e.g., "iPhone", "#AI")
            max_results (int): Number of tweets (10-100)
            lang (str): Language code ('en' for English)
        
        Returns:
            list: List of tweet dictionaries
        """
        print(f"\n Searching for: '{query}'")
        print(f" Requesting {max_results} tweets...")
        
        tweets_data = []
        
        try:
            # Search recent tweets (excludes retweets)
            response = self.client.search_recent_tweets(
                query=f"{query} lang:{lang} -is:retweet",
                max_results=max_results,
                tweet_fields=['created_at', 'public_metrics', 'lang'],
                expansions=['author_id'],
                user_fields=['username', 'verified']
            )
            
            if response.data:
                # Create user lookup
                users = {}
                if response.includes and 'users' in response.includes:
                    users = {user.id: user for user in response.includes['users']}
                
                # Process each tweet
                for tweet in response.data:
                    user = users.get(tweet.author_id)
                    
                    tweet_dict = {
                        'id': tweet.id,
                        'text': tweet.text,
                        'created_at': tweet.created_at,
                        'author_id': tweet.author_id,
                        'username': user.username if user else 'unknown',
                        'verified': user.verified if user else False,
                        'retweet_count': tweet.public_metrics['retweet_count'],
                        'reply_count': tweet.public_metrics['reply_count'],
                        'like_count': tweet.public_metrics['like_count'],
                        'quote_count': tweet.public_metrics['quote_count'],
                        'language': tweet.lang,
                        'collected_at': datetime.now(),
                        'search_query': query
                    }
                    tweets_data.append(tweet_dict)
                
                print(f" Collected {len(tweets_data)} tweets")
            else:
                print(" No tweets found for this query")
            
        except tweepy.TweepyException as e:
            print(f" Error: {e}")
        
        return tweets_data
    
    def collect_multiple_queries(self, queries, tweets_per_query=100):
        """
        Collect tweets for multiple search queries
        
        Args:
            queries (list): List of search terms
            tweets_per_query (int): Tweets per query
        
        Returns:
            DataFrame: All collected tweets
        """
        all_tweets = []
        
        for i, query in enumerate(queries, 1):
            print(f"Query {i}/{len(queries)}")
            
            tweets = self.collect_tweets(query, max_results=tweets_per_query)
            all_tweets.extend(tweets)
            
            # Wait between queries to be nice to the API
            if i < len(queries):
                print(" Waiting 3 seconds before next query...")
                time.sleep(3)
        
        df = pd.DataFrame(all_tweets)
        
        print(f" COLLECTION COMPLETE")
        print(f"Total tweets: {len(df)}")
        print(f"Unique users: {df['username'].nunique()}")
        
        return df
    
    def save_to_csv(self, df, filename='data/tweets.csv'):
        """Save tweets to CSV file"""
        df.to_csv(filename, index=False)
        print(f"\n Saved {len(df)} tweets to '{filename}'")
        return filename


if __name__ == "__main__":
    # Initialize collector
    print("TWITTER DATA COLLECTOR")
    
    collector = TweetCollector()
    
    # Define what to search for
    # queries = [
    #     "iPhone",
    #     "artificial intelligence",
    #     "climate change"
    # ]
    queries = [
    "iPhone",
    "Python programming"  # Just 2 topics instead of 3
]
    
    # Collect tweets
    # df = collector.collect_multiple_queries(queries, tweets_per_query=100)
    df = collector.collect_multiple_queries(queries, tweets_per_query=50)
    
    # Save to CSV
    if len(df) > 0:
        collector.save_to_csv(df)
        
        # Show summary
        print("COLLECTION SUMMARY")
        print(f"Total tweets: {len(df)}")
        print(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")
        print(f"Languages: {df['language'].value_counts().to_dict()}")
        
        print("\n Top 5 most liked tweets:")
        top_tweets = df.nlargest(5, 'like_count')[['text', 'like_count', 'username']]
        for idx, row in top_tweets.iterrows():
            print(f"\n  {row['like_count']} likes by @{row['username']}")
            print(f"  {row['text'][:100]}...")
        
        print("\n Data collection successful!")
        print(f"   Your tweets are saved in: data/tweets.csv")
    else:
        print("\n No tweets collected. Try different search terms.")