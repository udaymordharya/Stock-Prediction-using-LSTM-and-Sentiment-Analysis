import pandas as pd
import numpy as np
import ta

def add_indicators(df):
    df = df.copy()

    # Safety
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Returns
    df["Return_1"] = df["Close"].pct_change()
    df["LogRet"] = np.log(df["Close"] / df["Close"].shift(1))

    # SMA / EMA
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_20"] = ta.trend.EMAIndicator(df["Close"], 20).ema_indicator()
    df["EMA_50"] = ta.trend.EMAIndicator(df["Close"], 50).ema_indicator()

    # RSI
    df["RSI_14"] = ta.momentum.RSIIndicator(df["Close"], 14).rsi()

    # MACD
    macd = ta.trend.MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["Close"], 20, 2)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()

    # Volatility
    df["ATR_14"] = ta.volatility.AverageTrueRange(
        high=df["High"], low=df["Low"], close=df["Close"], window=14
    ).average_true_range()
    df["Volatility_20"] = df["LogRet"].rolling(20).std()

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df
