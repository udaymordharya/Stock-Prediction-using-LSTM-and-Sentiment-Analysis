import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

def scale_train_test(df, feature_cols, scaler_path):
    """
    Fit scaler on training data only, but return scaler + scaled full dataset.
    """
    train_size = int(len(df) * 0.8)
    df_train = df.iloc[:train_size]

    scaler = MinMaxScaler()
    scaler.fit(df_train[feature_cols].values)
    joblib.dump(scaler, scaler_path)

    scaled_all = scaler.transform(df[feature_cols].values)

    return scaled_all, scaler


def create_sequences(data, seq_len=120, close_index=0):
    """
    Builds sequences (X) and targets (y)
    """
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i][close_index])
    return np.array(X), np.array(y)
