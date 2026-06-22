"""
visualize.py — Plotting utilities for stock price and sentiment analysis.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import RESULTS_DIR

# ── Style ─────────────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = {
    "actual":    "#2563EB",
    "linear":    "#DC2626",
    "rf":        "#16A34A",
    "lstm":      "#9333EA",
    "positive":  "#22C55E",
    "negative":  "#EF4444",
    "neutral":   "#94A3B8",
    "volume":    "#64748B",
}


def _save(fig, name: str):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Saved → {path}")
    plt.close(fig)


# ── 1. Candlestick + Volume ───────────────────────────────────────────────────

def plot_candlestick(df: pd.DataFrame, ticker: str = "STOCK"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25],
                        subplot_titles=(f"{ticker} Price", "Volume"))

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"].squeeze(),
        high=df["High"].squeeze(),
        low=df["Low"].squeeze(),
        close=df["Close"].squeeze(),
        name="OHLC",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=df.index,
        y=df["Volume"].squeeze(),
        name="Volume",
        marker_color=COLORS["volume"],
    ), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} — Candlestick Chart",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        height=600,
    )
    path = os.path.join(RESULTS_DIR, f"{ticker}_candlestick.html")
    fig.write_html(path)
    print(f"[viz] Saved → {path}")
    return fig


# ── 2. Technical Indicators ───────────────────────────────────────────────────

def plot_indicators(df: pd.DataFrame, ticker: str = "STOCK"):
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)

    close = df["Close"].squeeze()

    # Price + Bollinger Bands
    axes[0].plot(df.index, close, label="Close", color=COLORS["actual"], lw=1.5)
    axes[0].plot(df.index, df["SMA_20"], "--", label="SMA 20", alpha=0.7)
    axes[0].plot(df.index, df["SMA_50"], "--", label="SMA 50", alpha=0.7)
    axes[0].fill_between(df.index, df["BB_lower"], df["BB_upper"],
                         alpha=0.15, label="Bollinger Bands")
    axes[0].set_title("Price & Bollinger Bands")
    axes[0].legend(fontsize=8)

    # MACD
    axes[1].plot(df.index, df["MACD"],     label="MACD",   color="#3B82F6")
    axes[1].plot(df.index, df["MACD_sig"], label="Signal", color="#F97316")
    axes[1].bar(df.index, df["MACD_dif"],  label="Hist",   color="#94A3B8", alpha=0.5)
    axes[1].axhline(0, color="white", linewidth=0.8, linestyle="--")
    axes[1].set_title("MACD")
    axes[1].legend(fontsize=8)

    # RSI
    axes[2].plot(df.index, df["RSI"], color="#A855F7")
    axes[2].axhline(70, color=COLORS["negative"], linestyle="--", alpha=0.7)
    axes[2].axhline(30, color=COLORS["positive"], linestyle="--", alpha=0.7)
    axes[2].set_ylim(0, 100)
    axes[2].set_title("RSI (14)")

    # Volume
    axes[3].bar(df.index, df["Volume"].squeeze(), color=COLORS["volume"], alpha=0.7)
    axes[3].set_title("Volume")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.suptitle(f"{ticker} — Technical Indicators", fontsize=14, y=1.01)
    plt.tight_layout()
    _save(fig, f"{ticker}_indicators.png")


# ── 3. Prediction vs Actual ───────────────────────────────────────────────────

def plot_predictions(results: dict, ticker: str = "STOCK"):
    """
    results = {
        'actual': pd.Series,
        'Linear': pd.Series,
        'RandomForest': pd.Series,
        'LSTM': pd.Series,
    }
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(results["actual"].index, results["actual"].values,
            label="Actual", color=COLORS["actual"], lw=2)

    model_colors = {
        "Linear":       COLORS["linear"],
        "RandomForest": COLORS["rf"],
        "LSTM":         COLORS["lstm"],
    }
    for name, color in model_colors.items():
        if name in results:
            ax.plot(results[name].index, results[name].values,
                    label=name, color=color, lw=1.5, linestyle="--")

    ax.set_title(f"{ticker} — Predicted vs Actual Price", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    _save(fig, f"{ticker}_predictions.png")


# ── 4. Sentiment Distribution ─────────────────────────────────────────────────

def plot_sentiment_distribution(df: pd.DataFrame, ticker: str = "STOCK"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie
    counts = df["sentiment_label"].value_counts()
    colors = [COLORS.get(l.lower(), "#64748B") for l in counts.index]
    ax1.pie(counts, labels=counts.index, colors=colors,
            autopct="%1.1f%%", startangle=90)
    ax1.set_title("Sentiment Distribution")

    # Histogram of scores
    ax2.hist(df["sentiment"], bins=30, color=COLORS["actual"], alpha=0.8, edgecolor="white")
    ax2.axvline(0, color="white", linestyle="--", lw=1.2)
    ax2.set_xlabel("Sentiment Score")
    ax2.set_ylabel("Count")
    ax2.set_title("Sentiment Score Histogram")

    plt.suptitle(f"{ticker} — Tweet Sentiment Analysis", fontsize=13)
    plt.tight_layout()
    _save(fig, f"{ticker}_sentiment_dist.png")


# ── 5. Sentiment vs Price ─────────────────────────────────────────────────────

def plot_sentiment_vs_price(stock_df: pd.DataFrame,
                             daily_sentiment: pd.DataFrame,
                             ticker: str = "STOCK"):
    merged = stock_df[["Close"]].join(daily_sentiment["sentiment_mean"], how="inner")
    if merged.empty:
        print("[viz] No overlapping dates for sentiment-vs-price plot.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(merged.index, merged["Close"].squeeze(),
             color=COLORS["actual"], lw=1.8)
    ax1.set_ylabel("Close Price (USD)")
    ax1.set_title(f"{ticker} Price")

    colors = [COLORS["positive"] if s > 0 else COLORS["negative"]
              for s in merged["sentiment_mean"]]
    ax2.bar(merged.index, merged["sentiment_mean"], color=colors, alpha=0.8)
    ax2.axhline(0, color="white", lw=0.8, linestyle="--")
    ax2.set_ylabel("Mean Sentiment")
    ax2.set_title("Daily Twitter Sentiment")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.suptitle(f"{ticker} — Price vs Twitter Sentiment", fontsize=13)
    plt.tight_layout()
    _save(fig, f"{ticker}_sentiment_vs_price.png")


# ── 6. Feature Importance ─────────────────────────────────────────────────────

def plot_feature_importance(importances: pd.Series, ticker: str = "STOCK"):
    top = importances.head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    top.sort_values().plot(kind="barh", ax=ax, color=COLORS["rf"])
    ax.set_title(f"{ticker} — Random Forest Feature Importance (Top 15)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    _save(fig, f"{ticker}_feature_importance.png")


# ── 7. Metrics Comparison Table ───────────────────────────────────────────────

def plot_metrics_comparison(metrics: dict, ticker: str = "STOCK"):
    """
    metrics = {"Linear": {...}, "RandomForest": {...}, "LSTM": {...}}
    """
    df = pd.DataFrame(metrics).T
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    table = ax.table(
        cellText=df.round(4).values,
        colLabels=df.columns,
        rowLabels=df.index,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.3, 1.8)
    plt.title(f"{ticker} — Model Comparison", fontsize=13, pad=20)
    _save(fig, f"{ticker}_metrics.png")
