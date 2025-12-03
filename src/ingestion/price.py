import os
import pandas as pd

DATA_FOLDER = "data"
os.makedirs(DATA_FOLDER, exist_ok=True)

def download_stooq(ticker):
    """
    Download daily OHLCV from Stooq (stable, no rate limits)
    """
    file_path = f"{DATA_FOLDER}/{ticker.upper()}.csv"

    # Reuse local file if exists
    if os.path.exists(file_path):
        print(f"📂 Loading cached CSV: {file_path}")
        df = pd.read_csv(file_path)
        df["Date"] = pd.to_datetime(df["Date"])
        return df.sort_values("Date")

    url = f"https://stooq.com/q/d/l/?s={ticker}.us&i=d"
    print("📥 Downloading from Stooq:", url)

    df = pd.read_csv(url)

    df.rename(columns={
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Volume": "Volume"
    }, inplace=True)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    df.to_csv(file_path, index=False)
    print(f"💾 Saved CSV → {file_path}")
    return df
