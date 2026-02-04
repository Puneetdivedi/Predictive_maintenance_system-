import numpy as np
import pandas as pd

from predictive_maintenance.config import Config, DataConfig, FeatureConfig, HealthConfig, ModelConfig, RulesConfig, ThresholdConfig
from predictive_maintenance.pipeline import PredictiveMaintenancePipeline


def test_pipeline_fit_and_score():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=512, freq="S"),
            "sensor_1": np.random.normal(0, 1, 512),
            "sensor_2": np.random.normal(0, 1, 512),
            "sensor_3": np.random.normal(0, 1, 512),
        }
    )

    config = Config(
        data=DataConfig(
            timestamp_col="timestamp",
            sensor_cols=["sensor_1", "sensor_2", "sensor_3"],
            window_size=128,
            stride=64,
        ),
        features=FeatureConfig(
            time=["rms", "kurtosis", "skew", "crest_factor"],
            freq=["spectral_centroid"],
            envelope=["env_rms"],
        ),
        model=ModelConfig(type="isolation_forest", params={"n_estimators": 50, "random_state": 1}),
        threshold=ThresholdConfig(method="quantile", quantile=0.9),
        rules=RulesConfig(max_rms=5.0, max_kurtosis=8.0, max_env_rms=3.5),
        health=HealthConfig(ml_weight=0.7, rules_weight=0.3),
    )

    pipeline = PredictiveMaintenancePipeline(config)
    train_scores = pipeline.fit(df)
    assert "anomaly_score" in train_scores

    score_df = pipeline.score(df)
    assert "health_score" in score_df
    assert score_df["health_score"].between(0, 1).all()
