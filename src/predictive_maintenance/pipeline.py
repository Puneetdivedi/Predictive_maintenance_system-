from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .features import extract_feature_vector, window_time_series
from .models import AnomalyModel
from .rules import RuleEngine


@dataclass
class ScoreStats:
    min: float
    max: float

    def normalize(self, scores: np.ndarray) -> np.ndarray:
        denom = (self.max - self.min) + 1e-12
        normalized = (scores - self.min) / denom
        return np.clip(normalized, 0.0, 1.0)


@dataclass
class PipelineArtifacts:
    config: Config
    model: AnomalyModel
    threshold: float
    score_stats: ScoreStats


class PredictiveMaintenancePipeline:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.model = AnomalyModel(config.model.type, config.model.params)
        self.rule_engine = RuleEngine(
            max_rms=config.rules.max_rms,
            max_kurtosis=config.rules.max_kurtosis,
            max_env_rms=config.rules.max_env_rms,
        )
        self.threshold: float | None = None
        self.score_stats: ScoreStats | None = None

    def _build_feature_matrix(self, df: pd.DataFrame, sample_rate: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rows: List[Dict[str, Any]] = []
        meta_rows: List[Dict[str, Any]] = []

        for start_idx, window in window_time_series(
            df, self.config.data.window_size, self.config.data.stride
        ):
            feature_vector = extract_feature_vector(
                window,
                sensor_cols=self.config.data.sensor_cols,
                feature_time=self.config.features.time,
                feature_freq=self.config.features.freq,
                feature_env=self.config.features.envelope,
                sample_rate=sample_rate,
            )
            rows.append(feature_vector)

            meta: Dict[str, Any] = {"start_idx": start_idx, "end_idx": start_idx + self.config.data.window_size}
            ts_col = self.config.data.timestamp_col
            if ts_col in window.columns:
                meta["start_time"] = window[ts_col].iloc[0]
                meta["end_time"] = window[ts_col].iloc[-1]
            meta_rows.append(meta)

        feature_df = pd.DataFrame(rows)
        meta_df = pd.DataFrame(meta_rows)
        return feature_df, meta_df

    def fit(self, df: pd.DataFrame, sample_rate: float = 1.0) -> pd.DataFrame:
        feature_df, meta_df = self._build_feature_matrix(df, sample_rate=sample_rate)
        X = feature_df.to_numpy(dtype=float)

        self.model.fit(X)
        scores = self.model.score_samples(X)

        if self.config.threshold.method == "quantile":
            self.threshold = float(np.quantile(scores, self.config.threshold.quantile))
        else:
            raise ValueError(f"Unsupported threshold method: {self.config.threshold.method}")

        self.score_stats = ScoreStats(min=float(np.min(scores)), max=float(np.max(scores)))

        results = meta_df.copy()
        results["anomaly_score"] = scores
        results["threshold"] = self.threshold
        results["is_anomaly"] = results["anomaly_score"] >= results["threshold"]
        return results

    def score(self, df: pd.DataFrame, sample_rate: float = 1.0) -> pd.DataFrame:
        if self.threshold is None or self.score_stats is None:
            raise RuntimeError("Pipeline is not fitted")

        feature_df, meta_df = self._build_feature_matrix(df, sample_rate=sample_rate)
        X = feature_df.to_numpy(dtype=float)
        scores = self.model.score_samples(X)

        normalized = self.score_stats.normalize(scores)
        rule_scores: List[float] = []
        violations_list: List[str] = []
        for _, row in feature_df.iterrows():
            violations, rule_score = self.rule_engine.evaluate(row.to_dict())
            rule_scores.append(rule_score)
            violations_list.append(",".join(self.rule_engine.violated_rules(violations))
            )

        health_score = 1.0 - (
            self.config.health.ml_weight * normalized + self.config.health.rules_weight * np.array(rule_scores)
        )

        results = meta_df.copy()
        results["anomaly_score"] = scores
        results["normalized_score"] = normalized
        results["threshold"] = self.threshold
        results["is_anomaly"] = results["anomaly_score"] >= results["threshold"]
        results["rule_score"] = rule_scores
        results["violations"] = violations_list
        results["health_score"] = np.clip(health_score, 0.0, 1.0)
        return results

    def save(self, path: str | Path) -> None:
        if self.threshold is None or self.score_stats is None:
            raise RuntimeError("Pipeline is not fitted")
        payload = {
            "config": self.config,
            "model": self.model,
            "threshold": self.threshold,
            "score_stats": self.score_stats,
        }
        joblib.dump(payload, path)

    @staticmethod
    def load(path: str | Path) -> "PredictiveMaintenancePipeline":
        payload = joblib.load(path)
        pipeline = PredictiveMaintenancePipeline(payload["config"])
        pipeline.model = payload["model"]
        pipeline.threshold = payload["threshold"]
        pipeline.score_stats = payload["score_stats"]
        return pipeline
