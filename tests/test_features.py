import numpy as np
import pandas as pd

from predictive_maintenance.features import extract_feature_vector, window_time_series


def test_window_time_series():
    df = pd.DataFrame({"a": range(10)})
    windows = list(window_time_series(df, window_size=4, stride=2))
    assert len(windows) == 4
    assert windows[0][0] == 0
    assert windows[1][0] == 2


def test_extract_feature_vector():
    df = pd.DataFrame(
        {
            "sensor_1": np.linspace(0, 1, 64),
            "sensor_2": np.linspace(1, 2, 64),
        }
    )
    feats = extract_feature_vector(
        df,
        sensor_cols=["sensor_1", "sensor_2"],
        feature_time=["rms", "kurtosis", "skew", "crest_factor"],
        feature_freq=["spectral_centroid"],
        feature_env=["env_rms"],
        sample_rate=1.0,
    )
    assert "sensor_1_rms" in feats
    assert "sensor_2_rms" in feats
    assert all(np.isfinite(list(feats.values())))
