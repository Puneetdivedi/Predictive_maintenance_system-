from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from predictive_maintenance.config import load_config
from predictive_maintenance.io import load_sensor_csv
from predictive_maintenance.pipeline import PredictiveMaintenancePipeline


st.set_page_config(page_title="Predictive Maintenance System", layout="wide")

st.title("Predictive Maintenance Dashboard ...")
st.write(
    "Monitor equipment health using anomaly scores and rule-based alerts derived from time-series sensor data."
)

with st.sidebar:
    st.header("Configuration")
    config_path = st.text_input("Config path", value="configs/default.yaml")
    model_path = st.text_input("Model path", value="models/pipeline.joblib")
    data_source = st.radio("Data source", options=["Upload CSV", "Use local path"], index=0)
    data_path = st.text_input("Local data path", value="data/raw/sensors.csv")

uploaded = None
if data_source == "Upload CSV":
    uploaded = st.file_uploader("Upload sensor CSV", type=["csv"])


def load_data_from_upload(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_resource
def load_pipeline(path: str) -> PredictiveMaintenancePipeline:
    return PredictiveMaintenancePipeline.load(path)


@st.cache_data
def load_local_data(path: str, timestamp_col: str) -> pd.DataFrame:
    return load_sensor_csv(path, timestamp_col)


try:
    config = load_config(config_path)
except Exception as exc:
    st.error(f"Failed to load config: {exc}")
    st.stop()

if uploaded is not None:
    df = load_data_from_upload(uploaded)
else:
    if not Path(data_path).exists():
        st.info("Provide a CSV file or generate synthetic data via scripts/generate_synthetic_data.py")
        st.stop()
    df = load_local_data(data_path, config.data.timestamp_col)

if config.data.timestamp_col in df.columns:
    df[config.data.timestamp_col] = pd.to_datetime(df[config.data.timestamp_col])

if not Path(model_path).exists():
    st.warning("Model not found. Train one with scripts/train.py first.")
    st.stop()

pipeline = load_pipeline(model_path)

if st.button("Run scoring"):
    scores = pipeline.score(df)

    st.subheader("Health Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Windows", f"{len(scores):,}")
    col2.metric("Anomalies", f"{scores['is_anomaly'].sum():,}")
    col3.metric("Avg Health", f"{scores['health_score'].mean():.2f}")

    st.subheader("Anomaly Score Over Time")
    if "start_time" in scores.columns:
        fig_score = px.line(scores, x="start_time", y="anomaly_score")
    else:
        fig_score = px.line(scores, y="anomaly_score")
    st.plotly_chart(fig_score, use_container_width=True)

    st.subheader("Health Score Over Time")
    if "start_time" in scores.columns:
        fig_health = px.line(scores, x="start_time", y="health_score")
    else:
        fig_health = px.line(scores, y="health_score")
    st.plotly_chart(fig_health, use_container_width=True)

    st.subheader("Scored Windows")
    st.dataframe(scores.head(200))
