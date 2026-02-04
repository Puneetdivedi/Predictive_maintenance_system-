from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass(frozen=True)
class DataConfig:
    timestamp_col: str
    sensor_cols: List[str]
    window_size: int
    stride: int


@dataclass(frozen=True)
class FeatureConfig:
    time: List[str]
    freq: List[str]
    envelope: List[str]


@dataclass(frozen=True)
class ModelConfig:
    type: str
    params: Dict[str, Any]


@dataclass(frozen=True)
class ThresholdConfig:
    method: str
    quantile: float


@dataclass(frozen=True)
class RulesConfig:
    max_rms: float
    max_kurtosis: float
    max_env_rms: float


@dataclass(frozen=True)
class HealthConfig:
    ml_weight: float
    rules_weight: float


@dataclass(frozen=True)
class Config:
    data: DataConfig
    features: FeatureConfig
    model: ModelConfig
    threshold: ThresholdConfig
    rules: RulesConfig
    health: HealthConfig


def load_config(path: str | Path) -> Config:
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text())

    data = raw["data"]
    features = raw["features"]
    model = raw["model"]
    threshold = raw["threshold"]
    rules = raw["rules"]
    health = raw["health"]

    return Config(
        data=DataConfig(
            timestamp_col=data["timestamp_col"],
            sensor_cols=list(data["sensor_cols"]),
            window_size=int(data["window_size"]),
            stride=int(data["stride"]),
        ),
        features=FeatureConfig(
            time=list(features.get("time", [])),
            freq=list(features.get("freq", [])),
            envelope=list(features.get("envelope", [])),
        ),
        model=ModelConfig(type=model["type"], params=dict(model.get("params", {}))),
        threshold=ThresholdConfig(
            method=threshold.get("method", "quantile"),
            quantile=float(threshold.get("quantile", 0.98)),
        ),
        rules=RulesConfig(
            max_rms=float(rules.get("max_rms", 0.0)),
            max_kurtosis=float(rules.get("max_kurtosis", 0.0)),
            max_env_rms=float(rules.get("max_env_rms", 0.0)),
        ),
        health=HealthConfig(
            ml_weight=float(health.get("ml_weight", 0.7)),
            rules_weight=float(health.get("rules_weight", 0.3)),
        ),
    )
