from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import signal, stats


def window_time_series(
    df: pd.DataFrame, window_size: int, stride: int
) -> Iterable[Tuple[int, pd.DataFrame]]:
    n = len(df)
    start = 0
    while start + window_size <= n:
        end = start + window_size
        yield start, df.iloc[start:end]
        start += stride


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def crest_factor(x: np.ndarray) -> float:
    denom = rms(x) + 1e-12
    return float(np.max(np.abs(x)) / denom)


def spectral_centroid(x: np.ndarray, sample_rate: float = 1.0) -> float:
    x = x - np.mean(x)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    mag_sum = np.sum(spectrum) + 1e-12
    return float(np.sum(freqs * spectrum) / mag_sum)


def spectral_rms(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x))
    return float(np.sqrt(np.mean(np.square(spectrum))))


def spectral_kurtosis(x: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(x))
    return float(stats.kurtosis(spectrum, fisher=False, bias=False, nan_policy="omit"))


def envelope_rms(x: np.ndarray) -> float:
    analytic = signal.hilbert(x)
    env = np.abs(analytic)
    return rms(env)


def extract_features_for_sensor(
    x: np.ndarray,
    feature_time: List[str],
    feature_freq: List[str],
    feature_env: List[str],
    sample_rate: float,
) -> Dict[str, float]:
    feats: Dict[str, float] = {}

    if "rms" in feature_time:
        feats["rms"] = rms(x)
    if "kurtosis" in feature_time:
        feats["kurtosis"] = float(stats.kurtosis(x, fisher=False, bias=False, nan_policy="omit"))
    if "skew" in feature_time:
        feats["skew"] = float(stats.skew(x, bias=False, nan_policy="omit"))
    if "crest_factor" in feature_time:
        feats["crest_factor"] = crest_factor(x)

    if "spectral_centroid" in feature_freq:
        feats["spectral_centroid"] = spectral_centroid(x, sample_rate=sample_rate)
    if "spectral_rms" in feature_freq:
        feats["spectral_rms"] = spectral_rms(x)
    if "spectral_kurtosis" in feature_freq:
        feats["spectral_kurtosis"] = spectral_kurtosis(x)

    if "env_rms" in feature_env:
        feats["env_rms"] = envelope_rms(x)

    return feats


def extract_feature_vector(
    window: pd.DataFrame,
    sensor_cols: List[str],
    feature_time: List[str],
    feature_freq: List[str],
    feature_env: List[str],
    sample_rate: float = 1.0,
) -> Dict[str, float]:
    vector: Dict[str, float] = {}
    for sensor in sensor_cols:
        x = window[sensor].to_numpy(dtype=float)
        sensor_feats = extract_features_for_sensor(
            x,
            feature_time=feature_time,
            feature_freq=feature_freq,
            feature_env=feature_env,
            sample_rate=sample_rate,
        )
        for name, value in sensor_feats.items():
            vector[f"{sensor}_{name}"] = value

    return vector
