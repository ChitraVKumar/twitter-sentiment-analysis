import config
import tweepy

def test_connection():
    """Test if API credentials work"""
    print("TESTING TWITTER API CONNECTION")
    print("="*60)
    
    try:
        # Create client
        client = tweepy.Client(
            bearer_token=config.BEARER_TOKEN,
            consumer_key=config.API_KEY,
            consumer_secret=config.API_SECRET,
            access_token=config.ACCESS_TOKEN,
            access_token_secret=config.ACCESS_SECRET,
            wait_on_rate_limit=True
        )
        
        print("\n Authentication successful!")
        
        # Test search
        print("\n Testing tweet search...")
        response = client.search_recent_tweets(
            query="Python programming",
            max_results=10
        )
        
        if response.data:
            print(f"Retrieved {len(response.data)} tweets")
            print("\n Sample tweet:")
            print(f"   {response.data[0].text[:100]}...")
            
            print(" SUCCESS! YOUR API IS WORKING!")
        else:
            print("No tweets found, but auth works!")
        
    except tweepy.Unauthorized as e:
        print("\n ERROR: Invalid credentials")
        print("   Double-check your .env file")
        print(f"   Details: {e}")
        
    except tweepy.TooManyRequests:
        print("\n ERROR: Rate limit exceeded")
        print("   Wait 15 minutes and try again")
        
    except Exception as e:
        print(f"\n ERROR: {e}")

if __name__ == "__main__":
    test_connection()