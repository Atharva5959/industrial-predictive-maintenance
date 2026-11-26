
import numpy as np
import pandas as pd
import joblib
import time
import os
import glob

print("Industrial Predictive Maintenance Started")

while True:

    # Find available model versions
    models = glob.glob("models/model_v*.pkl")

    if models:
        latest_model = max(
            models,
            key=lambda x: int(x.split("_v")[1].split(".")[0])
        )
    else:
        latest_model = "models/anomaly_model.pkl"

    # Load model
    model = joblib.load(latest_model)

    # Generate vibration reading
    vibration = np.random.normal(0.5, 0.08)

    if np.random.random() < 0.2:
        vibration = np.random.normal(1.5, 0.25)

    data = pd.DataFrame({
        "vibration": [vibration]
    })

    prediction = model.predict(data)[0]

    print(f"Model: {latest_model} | Vibration: {vibration:.3f}", end=" ")

    if prediction == -1:
        print("| ALERT: Abnormal vibration detected!")
    else:
        print("| Machine Status: NORMAL")

    time.sleep(2)

