
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat

DATASET_PATH = "data/raw/cwru_repo/Data"
OUTPUT_PATH = "data/cwru_features.csv"

WINDOW_SIZE = 2048
STEP_SIZE = 2048


def extract_features(signal):
    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    variance = np.var(signal)
    peak = np.max(np.abs(signal))
    peak_to_peak = np.ptp(signal)
    crest_factor = peak / rms if rms != 0 else 0

    return {
        "rms": rms,
        "std": std,
        "variance": variance,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor
    }


def process_folder(folder, label):
    records = []
    folder_path = os.path.join(DATASET_PATH, folder)

    for filename in sorted(os.listdir(folder_path)):
        if not filename.endswith(".mat"):
            continue

        # Skip normal files found inside the fault folder
        if label == "Faulty" and filename.startswith("Normal"):
            continue

        file_path = os.path.join(folder_path, filename)
        data = loadmat(file_path)

        signal_key = next(
            (key for key in data if key.endswith("_DE_time")),
            None
        )

        if signal_key is None:
            print("Skipping:", filename)
            continue

        signal = data[signal_key].flatten()

        for start in range(
            0, len(signal) - WINDOW_SIZE + 1, STEP_SIZE
        ):
            window = signal[start:start + WINDOW_SIZE]

            features = extract_features(window)
            features["status"] = label
            features["source_file"] = filename

            records.append(features)

        print("Processed:", filename, "->", label)

    return records


def main():
    all_records = []

    all_records.extend(process_folder("Normal", "Normal"))
    all_records.extend(process_folder("12k_DE", "Faulty"))

    df = pd.DataFrame(all_records)

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature extraction completed!")
    print("Dataset shape:", df.shape)

    print("\nClass distribution:")
    print(df["status"].value_counts())

    print("\nNormal source files:")
    print(
        df[df["status"] == "Normal"]["source_file"]
        .nunique()
    )

    print("\nFault source files:")
    print(
        df[df["status"] == "Faulty"]["source_file"]
        .nunique()
    )

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

