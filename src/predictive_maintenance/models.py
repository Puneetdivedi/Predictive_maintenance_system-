from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


@dataclass
class AnomalyModel:
    model_type: str
    params: Dict[str, Any]
    estimator: Any | None = None

    def _build_estimator(self) -> Any:
        if self.model_type == "isolation_forest":
            return IsolationForest(**self.params)
        if self.model_type == "one_class_svm":
            return OneClassSVM(**self.params)
        raise ValueError(f"Unsupported model type: {self.model_type}")

    def fit(self, X: np.ndarray) -> "AnomalyModel":
        self.estimator = self._build_estimator()
        self.estimator.fit(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Model is not fitted")

        if self.model_type == "isolation_forest":
            scores = -self.estimator.score_samples(X)
        else:
            scores = -self.estimator.score_samples(X)

        return scores

    def save(self, path: str | Path) -> None:
        if self.estimator is None:
            raise RuntimeError("Model is not fitted")
        joblib.dump(
            {"model_type": self.model_type, "params": self.params, "estimator": self.estimator},
            path,
        )

    @staticmethod
    def load(path: str | Path) -> "AnomalyModel":
        payload = joblib.load(path)
        model = AnomalyModel(model_type=payload["model_type"], params=payload["params"])
        model.estimator = payload["estimator"]
        return model
