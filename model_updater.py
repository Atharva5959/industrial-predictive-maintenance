
import pandas as pd
import numpy as np
import joblib
import time
import os

from sklearn.ensemble import IsolationForest

os.makedirs("models", exist_ok=True)

version = 1

print("Automatic Model Update Scheduler Started")

while True:

    # Generate fresh vibration data
    normal = np.random.normal(0.5, 0.08, 1000)
    abnormal = np.random.normal(1.5, 0.25, 200)

    vibration = np.concatenate([normal, abnormal])

    df = pd.DataFrame({
        "vibration": vibration
    })

    # Train updated model
    model = IsolationForest(
        contamination=0.17,
        random_state=42
    )

    model.fit(df[["vibration"]])

    # Save new model version
    filename = f"models/model_v{version}.pkl"
    joblib.dump(model, filename)

    print(f"Model version {version} created successfully!")
    print(f"Saved: {filename}")

    version += 1

    # Wait 60 seconds before next update
    time.sleep(60)
