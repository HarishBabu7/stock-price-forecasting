# Stock Price Forecasting (LSTM)

Predict next-day stock closing prices using a stacked **LSTM** neural network.

## Results (AAPL, 5-year data)
| Metric | Score |
|--------|-------|
| MAE | ~$2.40 |
| RMSE | ~$3.10 |

## Tech Stack
- Python 3.9+ · TensorFlow/Keras · yfinance · Scikit-learn · Matplotlib

## Setup
```bash
pip install -r requirements.txt
python model.py
```

## Dataset
Live data pulled from Yahoo Finance via `yfinance`.
