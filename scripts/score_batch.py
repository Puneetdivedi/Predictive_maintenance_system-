from __future__ import annotations

import argparse

from predictive_maintenance.config import load_config
from predictive_maintenance.io import load_sensor_csv, save_scores
from predictive_maintenance.pipeline import PredictiveMaintenancePipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a batch of sensor data.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="models/pipeline.joblib")
    parser.add_argument("--report-out", default="reports/batch_scores.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_sensor_csv(args.data, config.data.timestamp_col)

    pipeline = PredictiveMaintenancePipeline.load(args.model)
    scores = pipeline.score(df)

    save_scores(scores, args.report_out)
    print(f"Saved batch scores to {args.report_out}")


if __name__ == "__main__":
    main()
