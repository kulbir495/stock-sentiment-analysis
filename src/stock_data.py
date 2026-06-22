"""
stock_data.py — Download and engineer features from Yahoo Finance.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
import ta
from src.config import DATA_DIR, STOCK_PERIOD, STOCK_INTERVAL


def fetch_stock_data(ticker: str = "AAPL",
                     period: str = STOCK_PERIOD,
                     interval: str = STOCK_INTERVAL) -> pd.DataFrame:
    print(f"[stock_data] Downloading {ticker} ({period}, {interval}) …")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df.dropna(inplace=True)

    # Fix yfinance MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"[stock_data] Got {len(df)} rows  ({df.index[0].date()} → {df.index[-1].date()})")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()
    vol   = df["Volume"].squeeze()

    # Trend
    df["SMA_20"]   = ta.trend.sma_indicator(close, window=20)
    df["SMA_50"]   = ta.trend.sma_indicator(close, window=50)
    df["EMA_12"]   = ta.trend.ema_indicator(close, window=12)
    df["EMA_26"]   = ta.trend.ema_indicator(close, window=26)
    macd_obj       = ta.trend.MACD(close)
    df["MACD"]     = macd_obj.macd()
    df["MACD_sig"] = macd_obj.macd_signal()
    df["MACD_dif"] = macd_obj.macd_diff()

    # Momentum
    df["RSI"]     = ta.momentum.rsi(close, window=14)
    stoch         = ta.momentum.StochasticOscillator(high, low, close)
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    # Volatility
    bb             = ta.volatility.BollingerBands(close, window=20)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_width"] = bb.bollinger_wband()
    df["ATR"]      = ta.volatility.average_true_range(high, low, close, window=14)

    # Volume
    df["OBV"] = ta.volume.on_balance_volume(close, vol)

    # Returns
    df["Return_1d"] = close.pct_change(1)
    df["Return_5d"] = close.pct_change(5)

    # Target: next-day close
    df["Target"] = close.shift(-1)

    df.dropna(inplace=True)
    return df


def save_stock_data(df: pd.DataFrame, ticker: str) -> str:
    path = os.path.join(DATA_DIR, f"{ticker}_stock_data.csv")
    df.to_csv(path)
    print(f"[stock_data] Saved → {path}")
    return path


def load_stock_data(ticker: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{ticker}_stock_data.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df