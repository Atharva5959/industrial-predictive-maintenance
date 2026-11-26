
import os
import glob
import time
import numpy as np
import pandas as pd
import streamlit as st
import joblib

from scipy.io import loadmat

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Industrial Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial Predictive Maintenance")
st.caption(
    "Real-Time Bearing Monitoring | "
    "NVIDIA Jetson Orin Nano | CWRU Dataset"
)

# ==================================================
# 2. CONFIGURATION
# ==================================================

MODEL_PATH = "models/cwru_anomaly_model.pkl"
EVALUATION_PATH = "results/cwru_evaluation.csv"

DATASET_PATH = "data/raw/cwru_repo/Data"

WINDOW_SIZE = 2048
STEP_SIZE = 2048

FEATURES = [
    "rms",
    "std",
    "variance",
    "peak",
    "peak_to_peak",
    "crest_factor"
]

# ==================================================
# 3. LOAD TRAINED MODEL
# ==================================================

if not os.path.exists(MODEL_PATH):
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

# ==================================================
# 4. LOAD MODEL EVALUATION RESULTS
# ==================================================

evaluation = None

if os.path.exists(EVALUATION_PATH):
    evaluation = pd.read_csv(EVALUATION_PATH).iloc[0]

# ==================================================
# 5. FEATURE EXTRACTION
# ==================================================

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


# ==================================================
# 6. LOAD MATLAB VIBRATION SIGNAL
# ==================================================

@st.cache_data
def load_signal(file_path):

    data = loadmat(file_path)

    signal_key = next(
        (
            key for key in data
            if key.endswith("_DE_time")
        ),
        None
    )

    if signal_key is None:
        raise ValueError(
            "Drive-end vibration signal not found."
        )

    signal = data[signal_key].flatten()

    rpm_keys = [
        key for key in data
        if key.endswith("RPM")
    ]

    rpm = (
        int(data[rpm_keys[0]][0][0])
        if rpm_keys else None
    )

    return signal, rpm


# ==================================================
# 7. FIND CWRU DATASET FILES
# ==================================================

normal_files = glob.glob(
    os.path.join(DATASET_PATH, "Normal", "*.mat")
)

fault_files = [
    file for file in glob.glob(
        os.path.join(DATASET_PATH, "12k_DE", "*.mat")
    )
    if not os.path.basename(file).startswith("Normal")
]

all_files = normal_files + fault_files

if not all_files:
    st.error("No CWRU dataset files found.")
    st.stop()


file_options = {}

for path in sorted(all_files):

    filename = os.path.basename(path)

    if filename.startswith("Normal"):
        label = "Normal"
    else:
        label = "Faulty"

    display_name = f"{filename} ({label})"

    file_options[display_name] = path


# ==================================================
# 8. SESSION STATE
# ==================================================

if "readings" not in st.session_state:
    st.session_state.readings = []

if "window_index" not in st.session_state:
    st.session_state.window_index = 0

if "selected_file" not in st.session_state:
    st.session_state.selected_file = None


# ==================================================
# 9. SIDEBAR SETTINGS
# ==================================================

st.sidebar.header("⚙️ Monitoring Settings")

selected_name = st.sidebar.selectbox(
    "Select Bearing Recording",
    list(file_options.keys())
)

selected_file = file_options[selected_name]

# Reset monitoring when recording changes
if selected_file != st.session_state.selected_file:

    st.session_state.selected_file = selected_file
    st.session_state.window_index = 0
    st.session_state.readings = []


# Load selected vibration signal
try:

    signal, rpm = load_signal(selected_file)

except Exception as error:

    st.error(f"Unable to load vibration signal: {error}")
    st.stop()


total_windows = (
    len(signal) - WINDOW_SIZE
) // STEP_SIZE + 1


st.sidebar.write(
    "Selected file:",
    os.path.basename(selected_file)
)

st.sidebar.write(
    "Signal samples:",
    len(signal)
)

st.sidebar.write(
    "Motor RPM:",
    rpm if rpm is not None else "Unavailable"
)

st.sidebar.write(
    "Window size:",
    WINDOW_SIZE
)

st.sidebar.write(
    "Total windows:",
    total_windows
)


if st.sidebar.button(
    "🔄 Reset Monitoring",
    use_container_width=True
):

    st.session_state.window_index = 0
    st.session_state.readings = []

    st.rerun()


# ==================================================
# 10. MACHINE MONITORING
# ==================================================

st.header("📊 Machine Monitoring")

readings = st.session_state.readings

normal_count = sum(
    r["Status"] == "NORMAL"
    for r in readings
)

anomaly_count = sum(
    r["Status"] == "ANOMALY"
    for r in readings
)

total_readings = len(readings)

anomaly_rate = (
    anomaly_count / total_readings * 100
    if total_readings else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Windows",
    total_readings
)

col2.metric(
    "Normal Windows",
    normal_count
)

col3.metric(
    "Anomalies",
    anomaly_count
)

col4.metric(
    "Anomaly Rate",
    f"{anomaly_rate:.2f}%"
)


# ==================================================
# 11. VIBRATION SIGNAL REPLAY
# ==================================================

st.subheader("🔍 Vibration Signal Replay")

st.write(
    "Process actual vibration measurements "
    "from the selected CWRU recording."
)


if st.session_state.window_index < total_windows:

    if st.button(
        "▶ Process Next Vibration Window",
        type="primary",
        use_container_width=True
    ):

        start = (
            st.session_state.window_index * STEP_SIZE
        )

        window = signal[
            start:start + WINDOW_SIZE
        ]

        # Extract six features
        features = extract_features(window)

        input_data = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        # Run local model inference
        inference_start = time.perf_counter()

        prediction = model.predict(input_data)[0]

        inference_time = (
            time.perf_counter() - inference_start
        ) * 1000

        status = (
            "NORMAL"
            if prediction == 1
            else "ANOMALY"
        )

        # Save prediction
        st.session_state.readings.append({

            "Window": st.session_state.window_index + 1,

            "Time": time.strftime("%H:%M:%S"),

            "RMS": features["rms"],

            "Standard Deviation": features["std"],

            "Variance": features["variance"],

            "Peak": features["peak"],

            "Peak to Peak": features["peak_to_peak"],

            "Crest Factor": features["crest_factor"],

            "Status": status,

            "Inference Time (ms)": inference_time

        })

        st.session_state.window_index += 1

        st.rerun()

else:

    st.success(
        "All vibration windows in this recording have been processed."
    )


# ==================================================
# 12. PROCESSING PROGRESS
# ==================================================

progress = min(
    st.session_state.window_index / total_windows,
    1.0
)

st.progress(progress)

st.caption(
    f"Processed {st.session_state.window_index} "
    f"of {total_windows} windows"
)


# ==================================================
# 13. CURRENT MACHINE STATUS
# ==================================================

if st.session_state.readings:

    df = pd.DataFrame(
        st.session_state.readings
    )

    latest = df.iloc[-1]

    st.subheader("🚦 Current Machine Status")

    if latest["Status"] == "NORMAL":

        st.success(
            "NORMAL: No anomaly detected in the latest window."
        )

    else:

        st.error(
            "ANOMALY DETECTED: Abnormal vibration pattern. "
            "Inspect the bearing and schedule maintenance."
        )


    # ==================================================
    # 14. LATEST VIBRATION FEATURES
    # ==================================================

    st.subheader("📈 Latest Vibration Features")

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "RMS",
        f"{latest['RMS']:.5f}"
    )

    f2.metric(
        "Standard Deviation",
        f"{latest['Standard Deviation']:.5f}"
    )

    f3.metric(
        "Variance",
        f"{latest['Variance']:.6f}"
    )

    f4, f5, f6 = st.columns(3)

    f4.metric(
        "Peak",
        f"{latest['Peak']:.5f}"
    )

    f5.metric(
        "Peak-to-Peak",
        f"{latest['Peak to Peak']:.5f}"
    )

    f6.metric(
        "Crest Factor",
        f"{latest['Crest Factor']:.4f}"
    )


    # ==================================================
    # 15. VIBRATION RMS HISTORY
    # ==================================================

    st.subheader("📉 Vibration RMS History")

    st.line_chart(
        df.set_index("Window")["RMS"]
    )


    # ==================================================
    # 16. CORRECTED ANOMALY HISTORY
    # ==================================================

    st.subheader("📊 Anomaly History")

    anomaly_history = df.copy()

    anomaly_history["Anomaly"] = (
        anomaly_history["Status"] == "ANOMALY"
    ).astype(int)

    anomaly_history["Cumulative Anomalies"] = (
        anomaly_history["Anomaly"].cumsum()
    )

    st.line_chart(
        anomaly_history.set_index("Window")[
            "Cumulative Anomalies"
        ]
    )

    st.caption(
        "Shows the cumulative number of anomalous windows detected."
    )


    # ==================================================
    # 17. INFERENCE PERFORMANCE
    # ==================================================

    st.subheader("⚡ Inference Performance")

    st.line_chart(
        df.set_index("Window")["Inference Time (ms)"]
    )

    st.caption(
        "Model prediction time for each processed window, "
        "excluding signal loading and feature extraction."
    )


    # ==================================================
    # 18. MONITORING HISTORY
    # ==================================================

    st.subheader("📋 Monitoring History")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # 19. MAINTENANCE ALERTS
    # ==================================================

    st.subheader("⚠️ Maintenance Alerts")

    alerts = df[
        df["Status"] == "ANOMALY"
    ]

    if not alerts.empty:

        st.warning(
            f"{len(alerts)} anomalous windows detected. "
            "Inspect the bearing condition."
        )

        st.dataframe(
            alerts[
                [
                    "Window",
                    "Time",
                    "RMS",
                    "Peak",
                    "Status"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No anomalies detected in the processed windows."
        )


    # ==================================================
    # 20. DOWNLOAD REPORT
    # ==================================================

    st.subheader("📥 Export Monitoring Report")

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download Monitoring Report",
        data=csv_data,
        file_name="predictive_maintenance_report.csv",
        mime="text/csv"
    )


else:

    st.info(
        "Select a recording and click "
        "'Process Next Vibration Window' to begin monitoring."
    )


# ==================================================
# 21. MODEL PERFORMANCE
# ==================================================

st.divider()

st.header("🤖 AI Model Performance")

if evaluation is not None:

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Accuracy",
        f"{evaluation['accuracy'] * 100:.2f}%"
    )

    m2.metric(
        "Precision",
        f"{evaluation['precision'] * 100:.2f}%"
    )

    m3.metric(
        "Recall",
        f"{evaluation['recall'] * 100:.2f}%"
    )

    m4.metric(
        "F1 Score",
        f"{evaluation['f1_score'] * 100:.2f}%"
    )

    st.caption(
        "Metrics are from the saved recording-level test evaluation."
    )

else:

    st.warning(
        "Model evaluation results file not found."
    )


# ==================================================
# 22. EDGE DEPLOYMENT INFORMATION
# ==================================================

st.divider()

st.header("🖥️ Edge Deployment Information")

c1, c2, c3 = st.columns(3)

c1.info(
    "Device: NVIDIA Jetson Orin Nano"
)

c2.info(
    "Inference: Local Isolation Forest"
)

c3.info(
    "Dataset: CWRU Bearing Dataset"
)

st.caption(
    "This application replays recorded vibration measurements "
    "from the CWRU dataset. It does not currently receive data "
    "from a physical vibration sensor."
)

