
# Industrial Predictive Maintenance Node using Edge AI

## Overview

An edge-based industrial predictive maintenance prototype that detects abnormal bearing vibration patterns using Machine Learning.

The project is deployed on an NVIDIA Jetson Orin Nano and uses a Dockerized Streamlit dashboard to display anomaly detection results.

## Problem Statement

Industrial bearing failures can cause unexpected machine downtime. This project demonstrates how vibration data can be analysed locally to identify abnormal operating patterns and support predictive maintenance.

## Technologies Used

- Python
- NumPy and Pandas
- SciPy
- Scikit-learn
- Isolation Forest
- Streamlit
- Docker
- NVIDIA Jetson Orin Nano

## Dataset

The project uses the Case Western Reserve University (CWRU) Bearing Dataset.

The current implementation uses:
- Normal bearing recordings
- 12k_DE faulty bearing recordings

Raw vibration signals are divided into windows of 2048 samples.

## Feature Extraction

Six statistical features are extracted:

1. RMS
2. Standard Deviation
3. Variance
4. Peak
5. Peak-to-Peak
6. Crest Factor

## Machine Learning Model

Isolation Forest is trained using only normal vibration training windows.

The model identifies unusual vibration patterns as anomalies.

### Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 97.86% |
| Precision | 97.36% |
| Recall | 100% |
| F1 Score | 98.66% |
| Balanced Accuracy | 94.92% |

These results are from the project's held-out CWRU test split and are not a guarantee of performance on real industrial machines.

## Project Architecture

CWRU Dataset
      |
      v
Feature Extraction
      |
      v
Feature CSV
      |
      v
Isolation Forest Training
      |
      v
Saved Model
      |
      v
Streamlit Dashboard
      |
      v
Docker Deployment on Jetson Orin Nano

## Project Structure

- extract_features.py - Extracts statistical features from vibration recordings.
- train_model.py - Trains and evaluates the Isolation Forest model.
- dashboard.py - Runs the Streamlit anomaly detection dashboard.
- models/ - Contains the trained model.
- results/ - Contains evaluation results.
- data/ - Contains the extracted feature dataset.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Extract features:

```bash
python extract_features.py
```

Train the model:

```bash
python train_model.py
```

Start the dashboard:

```bash
streamlit run dashboard.py
```

## Docker Deployment

Build the Docker image:

```bash
docker build -t predictive-maintenance-dashboard:latest .
```

Run the container with the model, results and CWRU recordings mounted:

```bash
docker run -d \
  --name predictive-dashboard \
  -p 8501:8501 \
  -v "$(pwd)/models:/app/models:ro" \
  -v "$(pwd)/results:/app/results:ro" \
  -v "$(pwd)/data/raw/cwru_repo/Data:/app/data/raw/cwru_repo/Data:ro" \
  predictive-maintenance-dashboard:latest
```

Open:

http://localhost:8501

## Hardware

NVIDIA Jetson Orin Nano Developer Kit (8GB).

The current Scikit-learn Isolation Forest inference runs on the Jetson CPU.

## Limitations

- Uses recorded vibration data, not a live physical sensor.
- Dashboard processes one window per button click.
- Does not predict Remaining Useful Life (RUL).
- Does not identify exact bearing fault types.
- Automated rolling model updates are not implemented.
- NVIDIA Fleet Command integration is not implemented.

## Future Scope

- Live vibration sensor integration.
- Automatic continuous anomaly detection.
- Scheduled rolling model updates.
- Fleet-level deployment and management.

## Author

Atharva Sonar
