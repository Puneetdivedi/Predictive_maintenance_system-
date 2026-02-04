from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RuleEngine:
    max_rms: float
    max_kurtosis: float
    max_env_rms: float

    def evaluate(self, features: Dict[str, float]) -> Tuple[Dict[str, bool], float]:
        violations: Dict[str, bool] = {}

        if self.max_rms > 0:
            rms_values = [v for k, v in features.items() if k.endswith("_rms")]
            violations["rms"] = any(v > self.max_rms for v in rms_values)
        else:
            violations["rms"] = False

        if self.max_kurtosis > 0:
            kurtosis_values = [v for k, v in features.items() if k.endswith("_kurtosis")]
            violations["kurtosis"] = any(v > self.max_kurtosis for v in kurtosis_values)
        else:
            violations["kurtosis"] = False

        if self.max_env_rms > 0:
            env_values = [v for k, v in features.items() if k.endswith("_env_rms")]
            violations["env_rms"] = any(v > self.max_env_rms for v in env_values)
        else:
            violations["env_rms"] = False

        rule_score = sum(1.0 for v in violations.values() if v) / max(len(violations), 1)
        return violations, rule_score

    @staticmethod
    def violated_rules(violations: Dict[str, bool]) -> List[str]:
        return [name for name, hit in violations.items() if hit]
