"""
models.py — Three prediction models for stock price forecasting.

  1. LinearRegressionModel  — baseline
  2. RandomForestModel      — ensemble, handles non-linearity
  3. LSTMModel              — deep learning, captures temporal patterns
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.config import (
    TEST_SIZE, RANDOM_STATE, LSTM_LOOKBACK,
    LSTM_EPOCHS, LSTM_BATCH_SIZE, MODELS_DIR,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def evaluation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    return dict(MSE=mse, RMSE=rmse, MAE=mae, R2=r2, MAPE=mape)


def train_test_split_time(df: pd.DataFrame, test_size: float = TEST_SIZE):
    """Chronological split — no shuffling."""
    n     = len(df)
    split = int(n * (1 - test_size))
    return df.iloc[:split], df.iloc[split:]


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"Target", "Open", "High", "Low", "Close", "Volume"}
    return [c for c in df.columns if c not in exclude]


# ── 1. Linear Regression ──────────────────────────────────────────────────────

class LinearRegressionModel:
    def __init__(self):
        self.model   = LinearRegression()
        self.scaler  = MinMaxScaler()
        self.metrics = {}
        self.feature_cols = []

    def fit(self, df: pd.DataFrame):
        self.feature_cols = get_feature_columns(df)
        train, test = train_test_split_time(df)

        X_train = self.scaler.fit_transform(train[self.feature_cols])
        y_train = train["Target"].values
        X_test  = self.scaler.transform(test[self.feature_cols])
        y_test  = test["Target"].values

        self.model.fit(X_train, y_train)
        y_pred  = self.model.predict(X_test)

        self.metrics = evaluation_metrics(y_test, y_pred)
        self._test_index = test.index
        self._y_test  = y_test
        self._y_pred  = y_pred
        print("[LinearRegression] Metrics:", self.metrics)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(X[self.feature_cols])
        return self.model.predict(Xs)

    def save(self, ticker: str):
        path = os.path.join(MODELS_DIR, f"{ticker}_linear.pkl")
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_cols": self.feature_cols}, path)
        print(f"[LinearRegression] Saved → {path}")

    @classmethod
    def load(cls, ticker: str):
        path  = os.path.join(MODELS_DIR, f"{ticker}_linear.pkl")
        state = joblib.load(path)
        obj   = cls()
        obj.model, obj.scaler, obj.feature_cols = (
            state["model"], state["scaler"], state["feature_cols"])
        return obj


# ── 2. Random Forest ──────────────────────────────────────────────────────────

class RandomForestModel:
    def __init__(self, n_estimators: int = 200):
        self.model   = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self.scaler  = MinMaxScaler()
        self.metrics = {}
        self.feature_cols = []
        self.feature_importances_ = None

    def fit(self, df: pd.DataFrame):
        self.feature_cols = get_feature_columns(df)
        train, test = train_test_split_time(df)

        X_train = self.scaler.fit_transform(train[self.feature_cols])
        y_train = train["Target"].values
        X_test  = self.scaler.transform(test[self.feature_cols])
        y_test  = test["Target"].values

        self.model.fit(X_train, y_train)
        y_pred  = self.model.predict(X_test)

        self.metrics = evaluation_metrics(y_test, y_pred)
        self.feature_importances_ = pd.Series(
            self.model.feature_importances_, index=self.feature_cols
        ).sort_values(ascending=False)

        self._test_index = test.index
        self._y_test  = y_test
        self._y_pred  = y_pred
        print("[RandomForest] Metrics:", self.metrics)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(X[self.feature_cols])
        return self.model.predict(Xs)

    def save(self, ticker: str):
        path = os.path.join(MODELS_DIR, f"{ticker}_rf.pkl")
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_cols": self.feature_cols}, path)
        print(f"[RandomForest] Saved → {path}")

    @classmethod
    def load(cls, ticker: str):
        path  = os.path.join(MODELS_DIR, f"{ticker}_rf.pkl")
        state = joblib.load(path)
        obj   = cls()
        obj.model, obj.scaler, obj.feature_cols = (
            state["model"], state["scaler"], state["feature_cols"])
        return obj


# ── 3. LSTM ───────────────────────────────────────────────────────────────────

def _build_lstm_sequences(data: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i, 0])          # first column = Close / Target
    return np.array(X), np.array(y)


class LSTMModel:
    def __init__(self, lookback: int = LSTM_LOOKBACK):
        self.lookback = lookback
        self.scaler   = MinMaxScaler()
        self.model    = None
        self.metrics  = {}
        self.feature_cols = []

    def _build_model(self, n_features: int):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        from tensorflow.keras.optimizers import Adam

        model = Sequential([
            Input(shape=(self.lookback, n_features)),
            LSTM(128, return_sequences=True),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        return model

    def fit(self, df: pd.DataFrame):
        self.feature_cols = get_feature_columns(df)
        # put Target first so index-0 = price for inverse-transform
        cols   = ["Target"] + self.feature_cols
        data   = df[cols].values
        scaled = self.scaler.fit_transform(data)

        split  = int(len(scaled) * (1 - TEST_SIZE))
        train_sc, test_sc = scaled[:split], scaled[split:]

        X_train, y_train = _build_lstm_sequences(train_sc, self.lookback)
        X_test,  y_test  = _build_lstm_sequences(test_sc,  self.lookback)

        self.model = self._build_model(n_features=len(cols))
        self.model.fit(
            X_train, y_train,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH_SIZE,
            validation_data=(X_test, y_test),
            verbose=1,
        )

        y_pred_sc = self.model.predict(X_test).flatten()

        # Inverse-transform: pad zeros for non-target columns
        def inv(vals):
            pad = np.zeros((len(vals), len(cols)))
            pad[:, 0] = vals
            return self.scaler.inverse_transform(pad)[:, 0]

        y_test_r = inv(y_test)
        y_pred_r = inv(y_pred_sc)

        self.metrics = evaluation_metrics(y_test_r, y_pred_r)
        self._y_test = y_test_r
        self._y_pred = y_pred_r
        self._test_index = df.index[split + self.lookback:]
        print("[LSTM] Metrics:", self.metrics)
        return self

    def save(self, ticker: str):
        model_path  = os.path.join(MODELS_DIR, f"{ticker}_lstm.keras")
        scaler_path = os.path.join(MODELS_DIR, f"{ticker}_lstm_scaler.pkl")
        self.model.save(model_path)
        joblib.dump({"scaler": self.scaler, "feature_cols": self.feature_cols,
                     "lookback": self.lookback}, scaler_path)
        print(f"[LSTM] Saved → {model_path}")

    @classmethod
    def load(cls, ticker: str):
        from tensorflow.keras.models import load_model
        model_path  = os.path.join(MODELS_DIR, f"{ticker}_lstm.keras")
        scaler_path = os.path.join(MODELS_DIR, f"{ticker}_lstm_scaler.pkl")
        state = joblib.load(scaler_path)
        obj   = cls(lookback=state["lookback"])
        obj.model        = load_model(model_path)
        obj.scaler       = state["scaler"]
        obj.feature_cols = state["feature_cols"]
        return obj
