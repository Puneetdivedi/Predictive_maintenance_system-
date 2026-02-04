# ML-Powered Predictive Maintenance System (POC)

This project is an industry-grade proof of concept for predictive maintenance on multivariate time-series sensor data. It combines statistical and frequency-domain feature engineering with anomaly detection, threshold tuning, and hybrid ML + rule-based logic, and it ships with a Streamlit dashboard for equipment health monitoring.

**What we are building**
- Anomaly detection models on multivariate time-series sensor data
- Feature engineering in time, frequency, and envelope domains (RMS, kurtosis, FFT, envelope)
- Threshold tuning and hybrid ML + rule-based logic
- Streamlit dashboards for equipment health monitoring

**Key capabilities**
- Config-driven pipeline with repeatable training and scoring
- Modular feature extraction for time and frequency domains
- Model-agnostic anomaly scoring (Isolation Forest by default)
- Quantile-based threshold tuning for alerting
- Rule engine for safety limits and deterministic overrides
- Batch scoring and report generation

**Architecture**
- `FeatureExtractor` builds windowed features from raw sensor streams
- `AnomalyModel` learns normal behavior and produces anomaly scores
- `ThresholdTuner` derives alert thresholds from training scores
- `RuleEngine` enforces deterministic limits
- `PredictiveMaintenancePipeline` orchestrates training and scoring
- Streamlit app visualizes health, scores, and anomaly windows

**Quickstart**
1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Generate synthetic demo data

```bash
python scripts/generate_synthetic_data.py
```

3. Train a model and save artifacts

```bash
python scripts/train.py --config configs/default.yaml --data data/raw/sensors.csv
```

4. Score a batch and export results

```bash
python scripts/score_batch.py --config configs/default.yaml --data data/raw/sensors.csv
```

5. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

**Data format**
- CSV with a timestamp column and multiple sensor columns
- Default config expects `timestamp` and `sensor_1`, `sensor_2`, `sensor_3`

**Project structure**
- `app/` Streamlit application
- `configs/` Pipeline and model configuration
- `data/` Raw and processed data (not tracked)
- `models/` Saved model artifacts (not tracked)
- `reports/` Scoring outputs (not tracked)
- `scripts/` Training, scoring, and data generation utilities
- `src/predictive_maintenance/` Core library
- `tests/` Unit tests

**Notes**
- This is a POC scaffold that is easy to evolve into production-grade pipelines.
- Replace synthetic data with real sensor streams for actual deployments.
