from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def inject_spikes(x: np.ndarray, count: int, magnitude: float) -> None:
    idx = np.random.choice(len(x), size=count, replace=False)
    x[idx] += np.random.uniform(magnitude * 0.8, magnitude * 1.2, size=count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sensor data.")
    parser.add_argument("--output", default="data/raw/sensors.csv")
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    t = np.arange(args.samples)
    timestamps = pd.date_range("2025-01-01", periods=args.samples, freq="S")

    sensor_1 = np.sin(2 * np.pi * t / 200) + rng.normal(0, 0.1, size=args.samples)
    sensor_2 = np.cos(2 * np.pi * t / 120) + rng.normal(0, 0.1, size=args.samples)
    sensor_3 = 0.5 * np.sin(2 * np.pi * t / 50) + rng.normal(0, 0.15, size=args.samples)

    inject_spikes(sensor_1, count=30, magnitude=3.0)
    inject_spikes(sensor_2, count=25, magnitude=2.5)
    inject_spikes(sensor_3, count=20, magnitude=2.0)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "sensor_1": sensor_1,
            "sensor_2": sensor_2,
            "sensor_3": sensor_3,
        }
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved synthetic data to {output_path}")


if __name__ == "__main__":
    main()
