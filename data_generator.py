
import numpy as np
import pandas as pd
import os

# Create data directory
os.makedirs("data", exist_ok=True)

np.random.seed(42)

# Generate normal machine vibration
normal = np.random.normal(0.5, 0.08, 1000)

# Generate abnormal machine vibration
abnormal = np.random.normal(1.5, 0.25, 200)

# Combine both datasets
vibration = np.concatenate([normal, abnormal])

# Create labels
labels = (
    ["Normal"] * 1000 +
    ["Abnormal"] * 200
)

# Create dataframe
df = pd.DataFrame({
    "vibration": vibration,
    "status": labels
})

# Save dataset
df.to_csv("data/vibration_data.csv", index=False)

print("Vibration dataset generated successfully!")
print("\nDataset information:")
print(df.head())

print("\nTotal readings:", len(df))
print("Normal readings:", len(normal))
print("Abnormal readings:", len(abnormal))

print("\nDataset saved at data/vibration_data.csv")

