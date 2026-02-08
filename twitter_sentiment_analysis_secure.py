import re
import tweepy
from textblob import TextBlob
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class TwitterClient(object):
    '''
    Generic Twitter Class for sentiment analysis with secure credential management.
    '''
    def __init__(self):
        '''
        Class constructor or initialization method.
        '''
        # Load credentials from environment variables
        bearer_token = os.getenv('TWITTER_BEARER_TOKEN')
        consumer_key = os.getenv('TWITTER_CONSUMER_KEY')
        consumer_secret = os.getenv('TWITTER_CONSUMER_SECRET')
        access_token = os.getenv('TWITTER_ACCESS_TOKEN')
        access_token_secret = os.getenv('TWITTER_ACCESS_TOKEN_SECRET')

        # Validate credentials
        if not all([bearer_token, consumer_key, consumer_secret, access_token, access_token_secret]):
            print("⚠️  Warning: Some API credentials are missing!")
            print("Please create a ..env file with your Twitter API credentials.")
            print("See README.md for instructions.")
            return

        # attempt authentication
        try:
            # For Twitter API v2
            self.client = tweepy.Client(bearer_token=bearer_token,
                                       consumer_key=consumer_key,
                                       consumer_secret=consumer_secret,
                                       access_token=access_token,
                                       access_token_secret=access_token_secret,
                                       wait_on_rate_limit=True)
            
            # For Twitter API v1.1 (fallback)
            self.auth = tweepy.OAuthHandler(consumer_key, consumer_secret)
            self.auth.set_access_token(access_token, access_token_secret)
            self.api = tweepy.API(self.auth, wait_on_rate_limit=True)
            
            print("✓ Authentication successful!")
        except Exception as e:
            print(f"Error: Authentication Failed - {e}")

    def clean_tweet(self, tweet):
        '''
        Utility function to clean tweet text by removing links, special characters
        using simple regex statements.
        '''
        return ' '.join(re.sub(r"(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)", " ", tweet).split())

    def get_tweet_sentiment(self, tweet):
        '''
        Utility function to classify sentiment of passed tweet
        using textblob's sentiment method
        '''
        analysis = TextBlob(self.clean_tweet(tweet))
        polarity = analysis.sentiment.polarity
        
        if polarity > 0:
            return 'positive', polarity
        elif polarity == 0:
            return 'neutral', polarity
        else:
            return 'negative', polarity

    def get_tweets(self, query, count=100):
        '''
        Main function to fetch tweets and parse them using Twitter API v2.
        '''
        tweets = []

        try:
            response = self.client.search_recent_tweets(
                query=query,
                max_results=min(count, 100),
                tweet_fields=['created_at', 'public_metrics', 'lang'],
                expansions=['author_id'],
                user_fields=['username']
            )

            if response.data:
                for tweet in response.data:
                    if tweet.lang == 'en':
                        parsed_tweet = {}
                        parsed_tweet['text'] = tweet.text
                        sentiment, polarity = self.get_tweet_sentiment(tweet.text)
                        parsed_tweet['sentiment'] = sentiment
                        parsed_tweet['polarity'] = polarity
                        parsed_tweet['created_at'] = tweet.created_at
                        parsed_tweet['retweet_count'] = tweet.public_metrics['retweet_count']
                        parsed_tweet['like_count'] = tweet.public_metrics['like_count']
                        
                        if tweet.public_metrics['retweet_count'] > 0:
                            if parsed_tweet not in tweets:
                                tweets.append(parsed_tweet)
                        else:
                            tweets.append(parsed_tweet)
                
                print(f"✓ Successfully retrieved {len(tweets)} tweets!")
            else:
                print("No tweets found for the given query.")

            return tweets

        except tweepy.TweepyException as e:
            print(f"Error: {str(e)}")
            return []

    def visualize_sentiment(self, tweets, query):
        '''
        Function to create visualizations of sentiment analysis
        '''
        if not tweets:
            print("No tweets to visualize!")
            return

        sentiments = [tweet['sentiment'] for tweet in tweets]
        positive_count = sentiments.count('positive')
        negative_count = sentiments.count('negative')
        neutral_count = sentiments.count('neutral')
        
        total = len(tweets)
        positive_pct = (positive_count / total) * 100
        negative_pct = (negative_count / total) * 100
        neutral_pct = (neutral_count / total) * 100

        fig = plt.figure(figsize=(15, 10))
        fig.suptitle(f'Sentiment Analysis for "{query}"', fontsize=16, fontweight='bold')

        # Pie Chart
        ax1 = plt.subplot(2, 2, 1)
        colors = ['#90EE90', '#FFB6C6', '#FFD700']
        sizes = [positive_count, negative_count, neutral_count]
        labels = [f'Positive\n({positive_pct:.1f}%)', 
                 f'Negative\n({negative_pct:.1f}%)', 
                 f'Neutral\n({neutral_pct:.1f}%)']
        explode = (0.05, 0.05, 0.05)
        
        ax1.pie(sizes, explode=explode, labels=labels, colors=colors,
                autopct='%1.1f%%', shadow=True, startangle=90)
        ax1.set_title('Sentiment Distribution', fontweight='bold', pad=20)

        # Bar Chart
        ax2 = plt.subplot(2, 2, 2)
        sentiments_list = ['Positive', 'Negative', 'Neutral']
        counts = [positive_count, negative_count, neutral_count]
        bars = ax2.bar(sentiments_list, counts, color=colors, edgecolor='black', linewidth=1.5)
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontweight='bold')
        
        ax2.set_ylabel('Number of Tweets', fontweight='bold')
        ax2.set_title('Sentiment Count Comparison', fontweight='bold', pad=20)
        ax2.grid(axis='y', alpha=0.3)

        # Polarity Distribution
        ax3 = plt.subplot(2, 2, 3)
        polarities = [tweet['polarity'] for tweet in tweets]
        
        ax3.hist(polarities, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral Line')
        ax3.set_xlabel('Polarity Score', fontweight='bold')
        ax3.set_ylabel('Frequency', fontweight='bold')
        ax3.set_title('Polarity Score Distribution', fontweight='bold', pad=20)
        ax3.legend()
        ax3.grid(alpha=0.3)

        # Summary Statistics
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('off')
        
        summary_text = f"""
        ANALYSIS SUMMARY
        {'='*40}
        
        Total Tweets Analyzed: {total}
        
        Positive Tweets: {positive_count} ({positive_pct:.1f}%)
        Negative Tweets: {negative_count} ({negative_pct:.1f}%)
        Neutral Tweets: {neutral_count} ({neutral_pct:.1f}%)
        
        Average Polarity: {sum(polarities)/len(polarities):.3f}
        Max Polarity: {max(polarities):.3f}
        Min Polarity: {min(polarities):.3f}
        
        Most Liked Tweet:
        Likes: {max([t['like_count'] for t in tweets])}
        
        Most Retweeted:
        Retweets: {max([t['retweet_count'] for t in tweets])}
        """
        
        ax4.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center')

        plt.tight_layout()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'sentiment_analysis_{query.replace(" ", "_")}_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n✓ Visualization saved as '{filename}'")
        
        plt.show()

def main():
    print("="*60)
    print("TWITTER SENTIMENT ANALYSIS TOOL")
    print("="*60)
    
    api = TwitterClient()
    
    query = input("\nEnter search query (default: 'Python programming'): ").strip()
    if not query:
        query = 'Python programming'
    
    count_input = input("Enter number of tweets to analyze (default: 100): ").strip()
    count = int(count_input) if count_input.isdigit() else 100
    
    print(f"\nSearching for tweets about '{query}'...")
    print("-" * 60)
    
    tweets = api.get_tweets(query=query, count=count)

    if not tweets:
        print("\n❌ No tweets retrieved. Please check:")
        print("   1. Your API credentials in ..env file")
        print("   2. Your search query is valid")
        print("   3. You have an active internet connection")
        return

    ptweets = [tweet for tweet in tweets if tweet['sentiment'] == 'positive']
    ntweets = [tweet for tweet in tweets if tweet['sentiment'] == 'negative']
    neutral_tweets = [tweet for tweet in tweets if tweet['sentiment'] == 'neutral']
    
    total = len(tweets)
    
    print(f"\n{'='*60}")
    print("SENTIMENT ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"Positive tweets: {len(ptweets)} ({100*len(ptweets)/total:.1f}%)")
    print(f"Negative tweets: {len(ntweets)} ({100*len(ntweets)/total:.1f}%)")
    print(f"Neutral tweets:  {len(neutral_tweets)} ({100*len(neutral_tweets)/total:.1f}%)")
    print(f"{'='*60}")

    print("\n📊 POSITIVE TWEETS (Sample):")
    print("-" * 60)
    for i, tweet in enumerate(ptweets[:5], 1):
        print(f"{i}. {tweet['text'][:100]}...")
        print(f"   Polarity: {tweet['polarity']:.3f} | Likes: {tweet['like_count']} | RT: {tweet['retweet_count']}\n")

    print("\n📊 NEGATIVE TWEETS (Sample):")
    print("-" * 60)
    for i, tweet in enumerate(ntweets[:5], 1):
        print(f"{i}. {tweet['text'][:100]}...")
        print(f"   Polarity: {tweet['polarity']:.3f} | Likes: {tweet['like_count']} | RT: {tweet['retweet_count']}\n")

    print("\n📈 Generating visualizations...")
    api.visualize_sentiment(tweets, query)
    
    df = pd.DataFrame(tweets)
    csv_filename = f'tweets_{query.replace(" ", "_")}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    df.to_csv(csv_filename, index=False)
    print(f"✓ Data exported to '{csv_filename}'")
    
    print("\n✅ Analysis complete!")
    print("="*60)

if __name__ == "__main__":
    main()
