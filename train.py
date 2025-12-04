from preprocess import preprocess
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
import numpy as np


train_path = "data/train_FD001.txt"
test_path = "data/test_FD001.txt"
rul_path = "data/RUL_FD001.txt"


train_df, test_df, scaler = preprocess(train_path, test_path, rul_path)


sensor_cols = train_df.columns[2:-1]  


X_train = train_df[sensor_cols].values
y_train = train_df['RUL'].values


X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))


model = Sequential()
model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), activation='tanh'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse')


history = model.fit(X_train, y_train, epochs=15, batch_size=64)


model.save("model_rul.h5")

print("Entrenamiento completado y modelo guardado en model_rul.h5")
