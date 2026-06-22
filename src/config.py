"""
config.py — Central configuration for the Stock Price Prediction + Sentiment Analysis project.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Twitter API ──────────────────────────────────────────────────────────────
TWITTER_API_KEY            = os.getenv("TWITTER_API_KEY", "")
TWITTER_API_SECRET         = os.getenv("TWITTER_API_SECRET", "")
TWITTER_ACCESS_TOKEN       = os.getenv("TWITTER_ACCESS_TOKEN", "")
TWITTER_ACCESS_TOKEN_SECRET = os.getenv("TWITTER_ACCESS_TOKEN_SECRET", "")
TWITTER_BEARER_TOKEN       = os.getenv("TWITTER_BEARER_TOKEN", "")

# ── Stock Settings ────────────────────────────────────────────────────────────
DEFAULT_TICKER   = os.getenv("DEFAULT_TICKER", "AAPL")
STOCK_PERIOD     = "2y"          # yfinance period string
STOCK_INTERVAL   = "1d"         # daily candles

# ── Sentiment Settings ────────────────────────────────────────────────────────
TWEETS_PER_QUERY     = 100       # max tweets to fetch per query
SENTIMENT_MODEL      = "vader"   # "vader" | "textblob" | "transformers"
TRANSFORMERS_MODEL   = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# ── ML Settings ──────────────────────────────────────────────────────────────
TEST_SIZE            = 0.2
RANDOM_STATE         = 42
LSTM_LOOKBACK        = 60        # days to look back for LSTM
LSTM_EPOCHS = 10
LSTM_BATCH_SIZE      = 32

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

for _dir in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
    os.makedirs(_dir, exist_ok=True)
