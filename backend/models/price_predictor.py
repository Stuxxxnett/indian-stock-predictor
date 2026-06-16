import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from datetime import datetime, timedelta
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")


def fetch_training_data(ticker: str, period_days: int = 365):
    """Fetch 1 year of daily closing prices for training."""
    nse_ticker = f"{ticker.upper()}.NS"
    stock = yf.Ticker(nse_ticker)
    end = datetime.today()
    start = end - timedelta(days=period_days)
    df = stock.history(start=start, end=end)
    return df[["Close"]].dropna()


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def predict_next_30_days(ticker: str):
    """
    Train LSTM on 1 year of data, predict next 30 trading days.
    Returns a list of {date, predicted_price} dicts.
    """
    LOOKBACK = 60  # use last 60 days to predict next day

    # 1. Fetch data
    df = fetch_training_data(ticker, period_days=365)
    if len(df) < LOOKBACK + 10:
        raise ValueError(f"Not enough data for {ticker}")

    prices = df["Close"].values.reshape(-1, 1)

    # 2. Scale
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(prices)

    # 3. Build sequences
    X, y = [], []
    for i in range(LOOKBACK, len(scaled)):
        X.append(scaled[i - LOOKBACK:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # 4. Train/test split (80/20)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # 5. Build + train model
    model = build_lstm_model((LOOKBACK, 1))
    model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=16,
        validation_data=(X_test, y_test),
        verbose=0
    )

    # 6. Predict next 30 days iteratively
    last_sequence = scaled[-LOOKBACK:].tolist()
    predictions_scaled = []

    for _ in range(30):
        input_seq = np.array(last_sequence[-LOOKBACK:]).reshape(1, LOOKBACK, 1)
        next_price_scaled = model.predict(input_seq, verbose=0)[0][0]
        predictions_scaled.append(next_price_scaled)
        last_sequence.append([next_price_scaled])

    # 7. Inverse transform back to INR
    predictions = scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten().tolist()

    # 8. Generate future trading dates (skip weekends)
    future_dates = []
    current = datetime.today()
    while len(future_dates) < 30:
        current += timedelta(days=1)
        if current.weekday() < 5:  # Mon–Fri only
            future_dates.append(current.strftime("%Y-%m-%d"))

    return [
        {"date": d, "predicted_price": round(p, 2)}
        for d, p in zip(future_dates, predictions)
    ]