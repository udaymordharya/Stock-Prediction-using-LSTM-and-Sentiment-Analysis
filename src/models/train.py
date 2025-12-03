import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.ingestion.price import download_stooq
from src.features.indicators import add_indicators
from src.models.dataset import scale_train_test, create_sequences
from src.models.lstm_model import build_lstm
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange

SEQ_LEN = 120
TEST_SIZE = 0.2

def train(ticker):

    DATA_FOLDER = "data"
    MODEL_FOLDER = "models"
    os.makedirs(DATA_FOLDER, exist_ok=True)
    os.makedirs(MODEL_FOLDER, exist_ok=True)

    SCALER_PATH = f"{MODEL_FOLDER}/{ticker}_scaler.save"
    MODEL_PATH = f"{MODEL_FOLDER}/{ticker}_lstm_optionB.keras"

    print("📥 Downloading data...")
    df = download_stooq(ticker)
    df = add_indicators(df)

    print(f"📊 Data after indicators: {len(df)} rows")

    feature_cols = [
        "Close", "Open", "High", "Low", "Volume",
        "SMA_20", "SMA_50", "EMA_20", "EMA_50",
        "RSI_14", "MACD", "MACD_signal", "MACD_hist",
        "ATR_14", "Volatility_20", "BB_width",
        "Return_1", "LogRet"
    ]

    # Scale
    scaled_all, scaler = scale_train_test(df, feature_cols, SCALER_PATH)
    df_scaled = pd.DataFrame(scaled_all, columns=feature_cols)
    df_scaled["Date"] = df["Date"].values

    # Sequences
    close_index = feature_cols.index("Close")
    X, y = create_sequences(scaled_all, seq_len=SEQ_LEN, close_index=close_index)

    total = len(X)
    train_size = int(total * (1 - TEST_SIZE))

    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]

    print("🏗 Building model...")
    model = build_lstm((X_train.shape[1], X_train.shape[2]))

    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    ckpt = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_loss", verbose=1)

    print("⏳ Training model...")
    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        callbacks=[es, ckpt],
        verbose=2
    )

    print("💾 Best model saved:", MODEL_PATH)

    # ---------------- PREDICTION INVERSION -----------------

    preds_scaled = model.predict(X_test)

    inv_preds, inv_actual = [], []

    for i in range(len(preds_scaled)):
        idx = train_size + i + SEQ_LEN

        base = scaled_all[idx].copy()
        base[close_index] = preds_scaled[i][0]

        inv_pred = scaler.inverse_transform([base])[0][close_index]
        inv_true = scaler.inverse_transform([scaled_all[idx]])[0][close_index]

        inv_preds.append(inv_pred)
        inv_actual.append(inv_true)

    inv_preds = np.array(inv_preds)
    inv_actual = np.array(inv_actual)

    rmse = math.sqrt(mean_squared_error(inv_actual, inv_preds))
    mae = mean_absolute_error(inv_actual, inv_preds)

    print(f"📉 RMSE: {rmse:.4f}")
    print(f"📉 MAE: {mae:.4f}")

    # Plot results
    plt.figure(figsize=(12,6))
    plt.plot(inv_actual, label="Actual")
    plt.plot(inv_preds, label="Predicted")
    plt.title(f"{ticker} — Actual vs Predicted")
    plt.legend()
    plt.show()

    return model, scaler
