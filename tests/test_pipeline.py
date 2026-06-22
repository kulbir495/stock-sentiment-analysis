"""
tests/test_pipeline.py — Basic unit tests (run with: pytest tests/)
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest

from src.sentiment_analysis import clean_tweet, _mock_tweets, score_sentiment
from src.models import evaluation_metrics, train_test_split_time


# ── Sentiment Tests ───────────────────────────────────────────────────────────

def test_clean_tweet_removes_url():
    result = clean_tweet("Check this out https://t.co/abc123 @user #stocks")
    assert "https" not in result
    assert "@user" not in result
    assert "#" not in result


def test_mock_tweets_returns_list():
    tweets = _mock_tweets("AAPL")
    assert isinstance(tweets, list)
    assert len(tweets) > 0
    assert "text" in tweets[0]
    assert "clean_text" in tweets[0]


def test_vader_sentiment_range():
    tweets = _mock_tweets("TSLA")
    df = score_sentiment(tweets, method="vader")
    assert "sentiment" in df.columns
    assert df["sentiment"].between(-1.0, 1.0).all()


def test_textblob_sentiment_range():
    tweets = _mock_tweets("MSFT")
    df = score_sentiment(tweets, method="textblob")
    assert df["sentiment"].between(-1.0, 1.0).all()


def test_sentiment_label_values():
    tweets = _mock_tweets("GOOGL")
    df = score_sentiment(tweets, method="vader")
    valid_labels = {"Positive", "Negative", "Neutral"}
    assert set(df["sentiment_label"].unique()).issubset(valid_labels)


# ── Metrics Tests ─────────────────────────────────────────────────────────────

def test_evaluation_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    m = evaluation_metrics(y, y)
    assert m["MSE"]  == pytest.approx(0.0)
    assert m["RMSE"] == pytest.approx(0.0)
    assert m["R2"]   == pytest.approx(1.0)


def test_evaluation_metrics_keys():
    y_true = np.array([100, 110, 105, 120])
    y_pred = np.array([98,  112, 107, 118])
    m = evaluation_metrics(y_true, y_pred)
    for key in ("MSE", "RMSE", "MAE", "R2", "MAPE"):
        assert key in m


# ── Train/Test Split Tests ────────────────────────────────────────────────────

def test_train_test_split_chronological():
    dates = pd.date_range("2022-01-01", periods=100, freq="D")
    df    = pd.DataFrame({"Close": np.random.rand(100), "Target": np.random.rand(100)},
                          index=dates)
    train, test = train_test_split_time(df, test_size=0.2)
    assert len(train) == 80
    assert len(test)  == 20
    assert train.index[-1] < test.index[0], "Train must come before test (no data leakage)"
