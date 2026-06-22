"""
pipeline.py — End-to-end pipeline: fetch → engineer → sentiment → train → evaluate → visualize.

Usage:
    python -m src.pipeline --ticker AAPL --sentiment vader --skip-lstm
"""

import argparse
import pandas as pd

from src.config import DEFAULT_TICKER, SENTIMENT_MODEL
from src.stock_data import (
    fetch_stock_data, add_technical_indicators,
    save_stock_data, load_stock_data,
)
from src.sentiment_analysis import (
    fetch_tweets, score_sentiment, aggregate_daily_sentiment,
    save_sentiment_data, load_sentiment_data,
)
from src.models import LinearRegressionModel, RandomForestModel, LSTMModel
from src.visualize import (
    plot_candlestick, plot_indicators, plot_predictions,
    plot_sentiment_distribution, plot_sentiment_vs_price,
    plot_feature_importance, plot_metrics_comparison,
)


def run_pipeline(ticker: str = DEFAULT_TICKER,
                 sentiment_method: str = SENTIMENT_MODEL,
                 skip_lstm: bool = False,
                 use_cache: bool = False):

    print(f"\n{'='*60}")
    print(f"  STOCK PRICE PREDICTION + SENTIMENT ANALYSIS")
    print(f"  Ticker: {ticker}  |  Sentiment: {sentiment_method}")
    print(f"{'='*60}\n")

    # 1. Stock Data
    if use_cache:
        try:
            df = load_stock_data(ticker)
            print("[pipeline] Loaded cached stock data.")
        except FileNotFoundError:
            df = None

    if not use_cache or df is None:
        raw = fetch_stock_data(ticker)
        # Fix yfinance MultiIndex columns
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = add_technical_indicators(raw)
        save_stock_data(df, ticker)

    # Fix MultiIndex if loaded from cache
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"[pipeline] Stock data shape: {df.shape}")

    # 2. Sentiment Data
    tweets = fetch_tweets(query=f"${ticker}", days_back=30)
    tweet_df = score_sentiment(tweets, method=sentiment_method)
    daily_sent = aggregate_daily_sentiment(tweet_df)
    save_sentiment_data(tweet_df, ticker)

    # Merge sentiment into stock df
    daily_sent.index = pd.to_datetime(daily_sent.index)
    df.index = pd.to_datetime(df.index)
    df_merged = df.copy()
    df_merged["sentiment_mean"] = 0.0
    df_merged["tweet_count"] = 0.0
    for date in daily_sent.index:
        if date in df_merged.index:
            df_merged.loc[date, "sentiment_mean"] = daily_sent.loc[date, "sentiment_mean"]
            df_merged.loc[date, "tweet_count"] = daily_sent.loc[date, "tweet_count"]

    # 3. Train Models
    all_metrics = {}
    all_preds = {"actual": pd.Series(df_merged["Target"].values, index=df_merged.index)}

    # Linear Regression
    lr = LinearRegressionModel()
    lr.fit(df_merged)
    lr.save(ticker)
    all_metrics["Linear"] = lr.metrics
    all_preds["Linear"] = pd.Series(lr._y_pred, index=lr._test_index)

    # Random Forest
    rf = RandomForestModel()
    rf.fit(df_merged)
    rf.save(ticker)
    all_metrics["RandomForest"] = rf.metrics
    all_preds["RandomForest"] = pd.Series(rf._y_pred, index=rf._test_index)

    # LSTM (optional)
    if not skip_lstm:
        lstm = LSTMModel()
        lstm.fit(df_merged)
        lstm.save(ticker)
        all_metrics["LSTM"] = lstm.metrics
        all_preds["LSTM"] = pd.Series(lstm._y_pred, index=lstm._test_index)

    # 4. Print Results
    print(f"\n{'─'*50}")
    print("  MODEL COMPARISON")
    print(f"{'─'*50}")
    results_df = pd.DataFrame(all_metrics).T
    print(results_df.to_string())

    # 5. Visualizations
    raw_data = fetch_stock_data(ticker)
    if isinstance(raw_data.columns, pd.MultiIndex):
        raw_data.columns = raw_data.columns.get_level_values(0)
    plot_candlestick(raw_data, ticker)
    plot_indicators(df, ticker)
    plot_predictions(all_preds, ticker)
    plot_sentiment_distribution(tweet_df, ticker)
    plot_sentiment_vs_price(df, daily_sent, ticker)
    plot_feature_importance(rf.feature_importances_, ticker)
    plot_metrics_comparison(all_metrics, ticker)

    print("\n[pipeline] All done! Check the results/ folder for plots.")
    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Prediction + Sentiment Pipeline")
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Stock ticker symbol")
    parser.add_argument("--sentiment", default=SENTIMENT_MODEL,
                        choices=["vader", "textblob", "transformers"],
                        help="Sentiment analysis backend")
    parser.add_argument("--skip-lstm", action="store_true",
                        help="Skip the (slow) LSTM model")
    parser.add_argument("--cache", action="store_true",
                        help="Use cached stock data if available")
    args = parser.parse_args()

    run_pipeline(
        ticker=args.ticker,
        sentiment_method=args.sentiment,
        skip_lstm=args.skip_lstm,
        use_cache=args.cache,
    )