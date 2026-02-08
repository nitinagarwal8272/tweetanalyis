import streamlit as st
import tweepy
from textblob import TextBlob
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🐦", layout="wide")

class TwitterClient(object):
    '''
    Generic Twitter Class for sentiment analysis with secure credential management.
    '''
    def __init__(self):
        # Load credentials from environment variables
        # Try to get from st.secrets first (for cloud deployment), then os.getenv (local)
        try:
            bearer_token = st.secrets["TWITTER_BEARER_TOKEN"]
            consumer_key = st.secrets["TWITTER_CONSUMER_KEY"]
            consumer_secret = st.secrets["TWITTER_CONSUMER_SECRET"]
            access_token = st.secrets["TWITTER_ACCESS_TOKEN"]
            access_token_secret = st.secrets["TWITTER_ACCESS_TOKEN_SECRET"]
        except (FileNotFoundError, KeyError):
            bearer_token = os.getenv('TWITTER_BEARER_TOKEN')
            consumer_key = os.getenv('TWITTER_CONSUMER_KEY')
            consumer_secret = os.getenv('TWITTER_CONSUMER_SECRET')
            access_token = os.getenv('TWITTER_ACCESS_TOKEN')
            access_token_secret = os.getenv('TWITTER_ACCESS_TOKEN_SECRET')

        # Validate credentials
        if not all([bearer_token, consumer_key, consumer_secret, access_token, access_token_secret]):
            st.error("⚠️ Warning: Some API credentials are missing! Please check your .env file or Streamlit secrets.")
            self.client = None
            self.api = None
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
            auth = tweepy.OAuthHandler(consumer_key, consumer_secret)
            auth.set_access_token(access_token, access_token_secret)
            self.api = tweepy.API(auth, wait_on_rate_limit=True)
            
        except Exception as e:
            st.error(f"Error: Authentication Failed - {e}")
            self.client = None

    def clean_tweet(self, tweet):
        '''
        Utility function to clean tweet text by removing links, special characters
        using simple regex statements.
        '''
        import re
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

        if not self.client:
            return []

        try:
            with st.spinner(f"Fetching {count} tweets about '{query}'..."):
                response = self.client.search_recent_tweets(
                    query=query,
                    max_results=min(count, 100), # API limit per request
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
                
                return tweets
            else:
                st.info("No tweets found for the given query.")
                return []

        except tweepy.TweepyException as e:
            st.error(f"Error: {str(e)}")
            return []

def visualize_sentiment(tweets, query):
    '''
    Function to create visualizations of sentiment analysis
    '''
    if not tweets:
        return

    sentiments = [tweet['sentiment'] for tweet in tweets]
    positive_count = sentiments.count('positive')
    negative_count = sentiments.count('negative')
    neutral_count = sentiments.count('neutral')
    
    total = len(tweets)
    if total == 0: return

    positive_pct = (positive_count / total) * 100
    negative_pct = (negative_count / total) * 100
    neutral_pct = (neutral_count / total) * 100

    fig = plt.figure(figsize=(15, 10))
    # fig.suptitle(f'Sentiment Analysis for "{query}"', fontsize=16, fontweight='bold')

    # Pie Chart
    ax1 = plt.subplot(2, 2, 1)
    colors = ['#90EE90', '#FFB6C6', '#FFD700']
    sizes = [positive_count, negative_count, neutral_count]
    labels = [f'Positive\n({positive_pct:.1f}%)', 
             f'Negative\n({negative_pct:.1f}%)', 
             f'Neutral\n({neutral_pct:.1f}%)']
    explode = (0.05, 0.05, 0.05)
    
    # Avoid error if sum of sizes is 0 (though checked via total > 0)
    if sum(sizes) > 0:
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

    # Summary Statistics - rendered as table instead of text on plot for Streamlit
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    # Use ax4 for nothing in web view, or maybe just leave it blank to keep layout

    plt.tight_layout()
    st.pyplot(fig)

    return polarities

def main():
    st.title("🐦 Twitter Sentiment Analysis App")
    st.markdown("Analyze the sentiment of recent tweets about any topic.")

    # Sidebar for API Status
    with st.sidebar:
        st.header("Configuration")
        api = TwitterClient()
        if api.client:
            st.success("API Credentials Valid ✅")
        else:
            st.error("API Credentials Missing or Invalid ❌")
            st.info("Check your .env file or Streamlit Secrets.")

    # Main Input
    query = st.text_input("Enter search topic:", "Python programming")
    count = st.number_input("Number of tweets to analyze:", min_value=10, max_value=100, value=50, step=10)

    if st.button("Analyze Tweets"):
        if not api.client:
            st.error("Please configure API credentials first.")
            return

        tweets = api.get_tweets(query=query, count=count)

        if tweets:
            # Sentiment Logic
            ptweets = [tweet for tweet in tweets if tweet['sentiment'] == 'positive']
            ntweets = [tweet for tweet in tweets if tweet['sentiment'] == 'negative']
            neutral_tweets = [tweet for tweet in tweets if tweet['sentiment'] == 'neutral']
            total = len(tweets)
            
            # 1. High-level Metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Positive", f"{len(ptweets)}", f"{100*len(ptweets)/total:.1f}%")
            col2.metric("Negative", f"{len(ntweets)}", f"{100*len(ntweets)/total:.1f}%")
            col3.metric("Neutral", f"{len(neutral_tweets)}", f"{100*len(neutral_tweets)/total:.1f}%")

            st.markdown("---")
            
            # 2. Visualizations
            st.subheader("📊 Visualization Analysis")
            polarities = visualize_sentiment(tweets, query)

            # 3. Detailed Data
            st.markdown("---")
            st.subheader("📝 Tweet Samples")
            
            tab1, tab2 = st.tabs(["Positive Tweets", "Negative Tweets"])
            
            with tab1:
                for tweet in ptweets[:5]:
                    st.info(f"**{tweet['text']}**\n\n*Polarity: {tweet['polarity']:.2f} | Likes: {tweet['like_count']}*")
            
            with tab2:
                for tweet in ntweets[:5]:
                    st.error(f"**{tweet['text']}**\n\n*Polarity: {tweet['polarity']:.2f} | Likes: {tweet['like_count']}*")

            # 4. Raw Data Download
            st.markdown("---")
            st.subheader("📥 Download Data")
            df = pd.DataFrame(tweets)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Tweets as CSV",
                data=csv,
                file_name=f'tweets_{query}_{datetime.now().strftime("%Y%m%d")}.csv',
                mime='text/csv',
            )

if __name__ == "__main__":
    main()
