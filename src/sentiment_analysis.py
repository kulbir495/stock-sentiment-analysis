
"""
sentiment_analysis.py — Collect tweets and score their sentiment.
 
Supports three backends:
  • vader        — rule-based, fast, no GPU needed  (default)
  • textblob     — simple polarity/subjectivity
  • transformers — twitter-roberta-base (most accurate, needs internet)
"""
 
import os
import re
import json
import datetime
from datetime import timezone
import pandas as pd
import tweepy
from typing import List, Dict
 
from src.config import (
    TWITTER_BEARER_TOKEN,
    TWEETS_PER_QUERY,
    SENTIMENT_MODEL,
    TRANSFORMERS_MODEL,
    DATA_DIR,
)
 
 
# ── Text Cleaning ─────────────────────────────────────────────────────────────
 
def clean_tweet(text: str) -> str:
    """Remove URLs, mentions, hashtag symbols, and extra spaces."""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
 
 
# ── Twitter Fetcher ───────────────────────────────────────────────────────────
 
def fetch_tweets(query: str,
                 max_results: int = TWEETS_PER_QUERY,
                 days_back: int = 7) -> List[Dict]:
    """
    Fetch recent tweets matching `query` via Twitter API v2.
 
    Returns a list of dicts with keys: id, text, created_at, clean_text.
    Falls back to mock data if no bearer token is configured.
    """
    if not TWITTER_BEARER_TOKEN:
        print("[sentiment] No bearer token — using MOCK tweet data.")
        return _mock_tweets(query)
 
    client = tweepy.Client(bearer_token=TWITTER_BEARER_TOKEN, wait_on_rate_limit=True)
    start = datetime.datetime.now(timezone.utc) - datetime.timedelta(days=days_back)
 
    full_query = f"{query} -is:retweet lang:en"
    tweets = []
    try:
        response = client.search_recent_tweets(
            query=full_query,
            max_results=min(max_results, 100),
            start_time=start,
            tweet_fields=["created_at", "text"],
        )
        if response.data:
            for t in response.data:
                tweets.append({
                    "id": t.id,
                    "text": t.text,
                    "created_at": str(t.created_at),
                    "clean_text": clean_tweet(t.text),
                })
    except tweepy.errors.TweepyException as e:
        print(f"[sentiment] Twitter API error: {e}")
        return _mock_tweets(query)
 
    print(f"[sentiment] Fetched {len(tweets)} tweets for '{query}'")
    return tweets
 
 
def _mock_tweets(query: str) -> List[Dict]:
    """Generate realistic-looking mock tweets for demonstration."""
    samples = [
        f"{query} stock is looking bullish today! Strong earnings ahead 📈",
        f"Not sure about {query}, market feels uncertain right now 😐",
        f"Sold all my {query} shares, this company is going downhill 📉",
        f"{query} just hit a new all-time high! Best investment ever 🚀",
        f"Mixed signals on {query} — waiting for more data before buying",
        f"Analysts upgrade {query} — price target raised significantly!",
        f"{query} disappointing quarterly results, bearish outlook",
        f"Love the new products from {query}, long-term hold for me 💪",
        f"Short selling {query} — overvalued at current prices",
        f"{query} fundamentals remain strong despite market volatility",
    ]
    return [
        {
            "id": i,
            "text": s,
            "created_at": str(datetime.datetime.now(timezone.utc) - datetime.timedelta(hours=i * 2)),
            "clean_text": clean_tweet(s),
        }
        for i, s in enumerate(samples)
    ]
 
 
# ── Sentiment Scorers ─────────────────────────────────────────────────────────
 
def _score_vader(texts: List[str]) -> List[float]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    return [sia.polarity_scores(t)["compound"] for t in texts]
 
 
def _score_textblob(texts: List[str]) -> List[float]:
    from textblob import TextBlob
    return [TextBlob(t).sentiment.polarity for t in texts]
 
 
def _score_transformers(texts: List[str]) -> List[float]:
    from transformers import pipeline
    print(f"[sentiment] Loading transformer model: {TRANSFORMERS_MODEL}")
    pipe = pipeline("sentiment-analysis", model=TRANSFORMERS_MODEL, truncation=True)
    scores = []
    for result in pipe(texts, batch_size=16):
        label = result["label"].lower()
        score = result["score"]
        if "positive" in label:
            scores.append(score)
        elif "negative" in label:
            scores.append(-score)
        else:
            scores.append(0.0)
    return scores
 
 
def score_sentiment(tweets: List[Dict], method: str = SENTIMENT_MODEL) -> pd.DataFrame:
    """
    Add a `sentiment` column (float in [-1, 1]) to the tweet list.
 
    Returns a DataFrame.
    """
    df = pd.DataFrame(tweets)
    texts = df["clean_text"].tolist()
 
    if method == "vader":
        df["sentiment"] = _score_vader(texts)
    elif method == "textblob":
        df["sentiment"] = _score_textblob(texts)
    elif method == "transformers":
        df["sentiment"] = _score_transformers(texts)
    else:
        raise ValueError(f"Unknown sentiment method: {method}")
 
    df["sentiment_label"] = df["sentiment"].apply(
        lambda s: "Positive" if s > 0.05 else ("Negative" if s < -0.05 else "Neutral")
    )
    return df
 
 
# ── Aggregate to Daily ────────────────────────────────────────────────────────
 
def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert per-tweet sentiment to a daily mean score.
 
    Returns a DataFrame indexed by date with columns:
      sentiment_mean, sentiment_std, tweet_count
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["created_at"]).dt.date
    daily = (
        df.groupby("date")["sentiment"]
        .agg(sentiment_mean="mean", sentiment_std="std", tweet_count="count")
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily.set_index("date", inplace=True)
    daily.fillna(0, inplace=True)
    return daily
 
 
# ── Save / Load ───────────────────────────────────────────────────────────────
 
def save_sentiment_data(df: pd.DataFrame, ticker: str) -> str:
    path = os.path.join(DATA_DIR, f"{ticker}_sentiment.csv")
    df.to_csv(path)
    print(f"[sentiment] Saved → {path}")
    return path
 
 
def load_sentiment_data(ticker: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{ticker}_sentiment.csv")
    return pd.read_csv(path, index_col=0, parse_dates=True)
 