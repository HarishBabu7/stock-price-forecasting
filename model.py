"""
Stock Price Forecasting with LSTM
==================================
Predict next-day closing price using a stacked LSTM network.
"""

import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import joblib

SEQ_LEN = 60


def fetch_data(ticker="AAPL", period="5y"):
    return yf.download(ticker, period=period)[["Close"]]


def create_sequences(data, seq_len=SEQ_LEN):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def build_lstm(seq_len=SEQ_LEN):
    model = tf.keras.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(64),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train(ticker="AAPL"):
    df = fetch_data(ticker)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df.values)
    split = int(len(scaled) * 0.8)
    X_train, y_train = create_sequences(scaled[:split])
    X_test, y_test = create_sequences(scaled[split:])
    X_train = X_train.reshape(-1, SEQ_LEN, 1)
    X_test = X_test.reshape(-1, SEQ_LEN, 1)
    model = build_lstm()
    model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.1,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)], verbose=1)
    preds = scaler.inverse_transform(model.predict(X_test))
    actuals = scaler.inverse_transform(y_test.reshape(-1, 1))
    print(f"MAE: ${mean_absolute_error(actuals, preds):.2f}  RMSE: ${np.sqrt(mean_squared_error(actuals, preds)):.2f}")
    model.save("stock_lstm.h5")
    joblib.dump(scaler, "scaler.pkl")
    return model, scaler


if __name__ == "__main__":
    train("AAPL")
