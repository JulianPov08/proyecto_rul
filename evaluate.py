import numpy as np
from preprocess import preprocess
from model import create_sequences
from tensorflow.keras.models import load_model

train_df, test_df, rul_df = preprocess(
    "data/train_FD001.txt",
    "data/test_FD001.txt",
    "data/RUL_FD001.txt"
)

X_test, y_test = create_sequences(train_df)

model = load_model("models/lstm_rul.h5")

pred = model.predict(X_test)

mae = np.mean(np.abs(pred - y_test))

with open("outputs/metrics.txt", "w") as f:
    f.write(f"MAE: {mae}\n")

print("Evaluación completada ✔")
