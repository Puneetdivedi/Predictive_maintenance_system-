from __future__ import annotations

import argparse
from pathlib import Path

from predictive_maintenance.config import load_config
from predictive_maintenance.io import load_sensor_csv, save_scores
from predictive_maintenance.pipeline import PredictiveMaintenancePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train predictive maintenance model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-out", default="models/pipeline.joblib")
    parser.add_argument("--report-out", default="reports/train_scores.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_sensor_csv(args.data, config.data.timestamp_col)

    pipeline = PredictiveMaintenancePipeline(config)
    train_scores = pipeline.fit(df)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    pipeline.save(args.model_out)

    save_scores(train_scores, args.report_out)
    print(f"Saved model to {args.model_out}")
    print(f"Saved training scores to {args.report_out}")


if __name__ == "__main__":
    main()
