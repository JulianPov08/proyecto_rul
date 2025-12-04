import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import numpy as np

def create_sequences(df, seq_len=30):
    sensors = [c for c in df.columns if "sensor" in c]

    X, y = [], []
    for unit in df["unit"].unique():
        data = df[df["unit"] == unit]
        seq = data[sensors].values
        rul = data["RUL"].values

        for i in range(len(seq) - seq_len):
            X.append(seq[i:i+seq_len])
            y.append(rul[i+seq_len])

    return np.array(X), np.array(y)


def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model
