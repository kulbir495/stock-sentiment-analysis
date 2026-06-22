# 📈 Stock Price Prediction + Twitter Sentiment Analysis

An internship project that combines **machine learning** with **NLP-based sentiment analysis** to predict stock prices.

---

## Project Structure

```
stock_sentiment_project/
├── src/
│   ├── config.py              # All settings in one place
│   ├── stock_data.py          # Yahoo Finance downloader + technical indicators
│   ├── sentiment_analysis.py  # Twitter fetcher + VADER / TextBlob / Transformer scoring
│   ├── models.py              # Linear Regression, Random Forest, LSTM
│   ├── visualize.py           # All matplotlib / plotly charts
│   └── pipeline.py            # End-to-end runner (CLI)
├── notebooks/
│   └── 01_EDA_and_modeling.ipynb
├── tests/
│   └── test_pipeline.py
├── data/                      # Auto-created: CSV files saved here
├── models/                    # Auto-created: trained models saved here
├── results/                   # Auto-created: plots saved here
├── .env.example               # Copy → .env and fill in your keys
└── requirements.txt
```

---

## Quick Start

### 1. Clone / open in VS Code
```bash
cd stock_sentiment_project
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
```bash
cp .env.example .env
# Open .env and add your Twitter API keys (optional — mock data used if missing)
```

### 5. Run the full pipeline
```bash
# Quick run (skip slow LSTM)
python -m src.pipeline --ticker AAPL --skip-lstm

# Full run with LSTM
python -m src.pipeline --ticker TSLA --sentiment vader

# Use different sentiment backend
python -m src.pipeline --ticker MSFT --sentiment textblob
```

### 6. Or open the Jupyter notebook
```bash
jupyter notebook notebooks/01_EDA_and_modeling.ipynb
```

### 7. Run tests
```bash
pytest tests/ -v
```

---

## Models Explained

| Model | Type | Strengths |
|---|---|---|
| **Linear Regression** | Baseline | Fast, interpretable, good for linear trends |
| **Random Forest** | Ensemble | Handles non-linearity, feature importance |
| **LSTM** | Deep Learning | Captures sequential/temporal patterns |

---

## Sentiment Backends

| Backend | Speed | Accuracy | Notes |
|---|---|---|---|
| `vader` | ⚡ Fast | Good | Rule-based, finance-aware |
| `textblob` | ⚡ Fast | OK | Simple polarity scoring |
| `transformers` | 🐢 Slow | Best | Twitter-RoBERTa, needs internet |

---

## Output Files

After running, check the **results/** folder:

- `{TICKER}_candlestick.html` — Interactive price chart
- `{TICKER}_indicators.png` — SMA, MACD, RSI, Volume
- `{TICKER}_predictions.png` — Actual vs predicted price
- `{TICKER}_sentiment_dist.png` — Tweet sentiment breakdown
- `{TICKER}_sentiment_vs_price.png` — Sentiment correlated with price
- `{TICKER}_feature_importance.png` — Top 15 features (Random Forest)
- `{TICKER}_metrics.png` — Model comparison table

---

## Twitter API Setup (Optional)

1. Go to [developer.twitter.com](https://developer.twitter.com)
2. Create a project and app
3. Generate API keys and bearer token
4. Add them to your `.env` file

> Without Twitter API keys the project uses **mock tweet data** — perfect for development and demonstration.

---

## Key Technical Indicators Used

- **SMA 20 / 50** — Simple Moving Average
- **EMA 12 / 26** — Exponential Moving Average  
- **MACD** — Moving Average Convergence Divergence
- **RSI** — Relative Strength Index (14-day)
- **Bollinger Bands** — 20-day with 2σ bands
- **ATR** — Average True Range (volatility)
- **OBV** — On-Balance Volume
- **Stochastic Oscillator** — %K and %D

---

## Evaluation Metrics

- **RMSE** — Root Mean Squared Error (main metric)
- **MAE** — Mean Absolute Error
- **R²** — Coefficient of Determination
- **MAPE** — Mean Absolute Percentage Error

---

*Built for internship demonstration purposes. Not financial advice.*
