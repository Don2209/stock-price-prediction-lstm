# Stock Price Prediction Using LSTM Neural Networks

A deep learning project that uses a Long Short-Term Memory (LSTM) neural network to predict Apple (AAPL) stock closing prices based on 2 years of historical market data.

---

## Overview

This project walks through the full pipeline of time-series forecasting with LSTMs:

1. Download historical stock data via `yfinance`
2. Preprocess and normalize closing prices
3. Build sliding-window sequences (60-day lookback)
4. Train a stacked LSTM model with dropout regularization
5. Evaluate predictions using MSE, RMSE, and MAPE
6. Visualize actual vs. predicted prices

---

## Project Structure

```
lstm-project/
├── assignment_1..ipynb   # Main notebook (full pipeline)
└── README.md
```

---

## Requirements

- Python 3.8+
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- yfinance

Install dependencies:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn yfinance
```

---

## Model Architecture

```
Input: (60 time steps, 1 feature)
  └── LSTM(50 units, return_sequences=True)
  └── Dropout(0.2)
  └── LSTM(50 units, return_sequences=False)
  └── Dropout(0.2)
  └── Dense(25, relu)
  └── Dense(1)         ← predicted next-day price
```

- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE)
- **Early stopping:** patience = 5 epochs

---

## Results

The model is evaluated on a held-out 20% test set (chronological split). Key metrics:

| Metric | Description |
|--------|-------------|
| MSE    | Mean Squared Error (normalized scale) |
| RMSE   | Root Mean Squared Error (in USD) |
| MAPE   | Mean Absolute Percentage Error |

RMSE gives the most interpretable result — it represents the average dollar deviation between predicted and actual closing prices.

---

## How to Run

1. Clone the repo and open the project folder in VS Code
2. Open `assignment_1..ipynb`
3. Run all cells top to bottom (`Run All`)

Data is downloaded automatically from Yahoo Finance — no manual data files needed.

---

## Limitations

- Only uses closing price as input (univariate)
- Trained on 2 years of data — may not generalize across market regimes
- Not suitable for real investment decisions

## Future Improvements

- Add technical indicators (RSI, MACD, Volume) as additional features
- Train on a longer historical window (5–10 years)
- Experiment with Attention mechanisms or Transformer architectures
- Hyperparameter tuning with Keras Tuner

---

*Course Assignment — Deep Learning | March 2026*
