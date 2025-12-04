from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import numpy as np

def detect_anomalies(df):
    
    sensors = [c for c in df.columns if "sensor" in c]

  
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(df[sensors])

    model = IsolationForest(contamination=0.02, random_state=42)
    preds = model.fit_predict(X)

    df["anomaly"] = preds

    plt.figure(figsize=(10,4))
    plt.plot(preds, label="anomaly prediction")
    plt.title("Detección de anomalías (IsolationForest)")
    plt.legend()
    plt.savefig("outputs/anomalies.png")
    plt.close()

    return df, model
