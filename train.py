# ============================================================
# train.py — Oil Price Prediction using LSTM
# ============================================================
# What this script does:
#   1. Loads and preprocesses crude oil CSV data
#   2. Builds a simple LSTM model with Keras
#   3. Trains it to predict future Close prices
#   4. Saves the trained model and scaler to disk
#   5. Plots actual vs predicted prices & loss curves
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ─────────────────────────────────────────────
# CONFIG — tweak these to experiment
# ─────────────────────────────────────────────
DATA_PATH    = "data/Crude_Oil.csv"   # path to your CSV
MODEL_DIR    = "models"               # where to save model + scaler
SEQ_LENGTH   = 60                     # how many past days the model looks at
TEST_SPLIT   = 0.2                    # 20% of data used for testing
EPOCHS       = 50
BATCH_SIZE   = 32
FEATURE_COL  = "Close"               # column we want to predict


# ─────────────────────────────────────────────
# STEP 1 — Load & preprocess data
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load CSV, parse dates, sort chronologically, drop nulls."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df.dropna()
    print(f"[INFO] Loaded {len(df)} rows | {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


def scale_data(series: np.ndarray):
    """Fit MinMaxScaler on the series and return scaled values + scaler."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(series.reshape(-1, 1))
    return scaled, scaler


# ─────────────────────────────────────────────
# STEP 2 — Create sequences for LSTM input
# ─────────────────────────────────────────────
def create_sequences(data: np.ndarray, seq_len: int):
    """
    Build (X, y) pairs where:
      X[i] = data[i : i+seq_len]   (seq_len past timesteps)
      y[i] = data[i+seq_len]       (next value to predict)
    """
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────
# STEP 3 — Build LSTM model
# ─────────────────────────────────────────────
def build_model(seq_len: int) -> Sequential:
    """
    Simple 2-layer LSTM followed by a Dense output layer.
    Dropout helps prevent overfitting.
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)   # single output: next Close price (scaled)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()
    return model


# ─────────────────────────────────────────────
# STEP 4 — Plot helpers
# ─────────────────────────────────────────────
def plot_predictions(actual, predicted, dates, save_path="screenshots/prediction.png"):
    """Plot actual vs predicted Close prices."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(14, 5))
    plt.plot(dates, actual,    label="Actual Close",    color="steelblue", linewidth=1.5)
    plt.plot(dates, predicted, label="Predicted Close", color="tomato",    linewidth=1.5, linestyle="--")
    plt.title("Oil Price — Actual vs Predicted (Test Set)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"[INFO] Saved prediction plot → {save_path}")


def plot_loss(history, save_path="screenshots/loss.png"):
    """Plot training and validation loss over epochs."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"],     label="Train Loss",      color="steelblue")
    plt.plot(history.history["val_loss"], label="Validation Loss", color="tomato")
    plt.title("Model Loss (MSE) During Training")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"[INFO] Saved loss plot → {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load data
    df     = load_data(DATA_PATH)
    prices = df[FEATURE_COL].values          # raw Close price array
    dates  = df["Date"].values               # keep dates for plotting

    # 2. Scale to [0, 1]
    scaled, scaler = scale_data(prices)

    # 3. Create sequences
    X, y = create_sequences(scaled, SEQ_LENGTH)
    print(f"[INFO] Sequences — X: {X.shape}, y: {y.shape}")

    # 4. Train / test split (chronological — no shuffling!)
    split = int(len(X) * (1 - TEST_SPLIT))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    test_dates      = dates[SEQ_LENGTH + split:]     # dates aligned with test y
    print(f"[INFO] Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    # 5. Build & train model
    model = build_model(SEQ_LENGTH)

    early_stop = EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,    # 10% of training data → validation
        callbacks=[early_stop],
        verbose=1
    )

    # 6. Evaluate on test set
    test_loss = model.evaluate(X_test, y_test, verbose=0)
    print(f"[INFO] Test MSE (scaled): {test_loss:.6f}")

    # 7. Inverse-transform predictions back to USD
    y_pred_scaled = model.predict(X_test)
    y_pred  = scaler.inverse_transform(y_pred_scaled).flatten()
    y_true  = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # Simple error metric in original scale
    mae = np.mean(np.abs(y_true - y_pred))
    print(f"[INFO] Test MAE (USD): ${mae:.2f}")

    # 8. Save model + scaler
    model.save(os.path.join(MODEL_DIR, "lstm_oil_model.keras"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"[INFO] Model and scaler saved to '{MODEL_DIR}/'")

    # 9. Plots
    plot_predictions(y_true, y_pred, test_dates)
    plot_loss(history)

    print("\n[DONE] Training complete.")


if __name__ == "__main__":
    main()
