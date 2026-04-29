#!/usr/bin/env python
"""Baseline: gradient-boosted trees on six simple features.

Trains in ~5 minutes on a laptop CPU. Produces `model.pkl` which `predict.py`
loads at inference.

Prerequisites:
    python data/download_data.py   # one-time, ~500 MB download

Run:
    python baseline.py             # trains and saves model.pkl

Your job is to replace this file with something better. The grader only cares
about `predict.py` — this file just needs to produce a `model.pkl` that
`predict.py` can load.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import xgboost as xgb

DATA_DIR = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model.pkl"

FEATURES = ["pickup_zone", "dropoff_zone", "hour", "dow", "month", "passenger_count"]
SMOOTH_ALPHA = 50


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw request columns into the 6 model features."""
    ts = pd.to_datetime(df["requested_at"])
    return pd.DataFrame({
        "pickup_zone":     df["pickup_zone"].astype("int32"),
        "dropoff_zone":    df["dropoff_zone"].astype("int32"),
        "hour":            ts.dt.hour.astype("int8"),
        "dow":             ts.dt.dayofweek.astype("int8"),
        "month":           ts.dt.month.astype("int8"),
        "passenger_count": df["passenger_count"].astype("int8"),
    })[FEATURES]


def load_training_frame(path: Path, sample_path: Path | None = None) -> tuple[pd.DataFrame, str]:
    columns = [
        "pickup_zone",
        "dropoff_zone",
        "requested_at",
        "passenger_count",
        "duration_seconds",
    ]
    try:
        return pd.read_parquet(path, columns=columns), path.name
    except (MemoryError, pa.ArrowMemoryError):
        if sample_path is None or not sample_path.exists():
            raise
        print(f"Full train parquet is too large for memory; using {sample_path.name} instead.")
        return pd.read_parquet(sample_path, columns=columns), sample_path.name


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    sample_path = DATA_DIR / "sample_1M.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(
                f"Missing {p.name}. Run `python data/download_data.py` first."
            )

    print("Loading data...")
    train, train_source = load_training_frame(train_path, sample_path)
    dev = pd.read_parquet(
        dev_path,
        columns=["pickup_zone", "dropoff_zone", "requested_at", "passenger_count", "duration_seconds"],
    )
    print(f"  train: {len(train):,} rows ({train_source})")
    print(f"  dev:   {len(dev):,} rows")

    X_train = engineer_features(train)
    y_train = train["duration_seconds"].to_numpy()
    X_dev = engineer_features(dev)
    y_dev = dev["duration_seconds"].to_numpy()

    # Build smoothed zone-pair target encoding from training data
    pair_group = train.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"].agg(["mean", "count"]).reset_index()
    global_mean = train["duration_seconds"].mean()
    pair_group["smooth_mean"] = (
        (pair_group["count"] * pair_group["mean"] + SMOOTH_ALPHA * global_mean)
        / (pair_group["count"] + SMOOTH_ALPHA)
    )
    zone_means = { (int(r.pickup_zone), int(r.dropoff_zone)): float(r.smooth_mean) for r in pair_group.itertuples() }

    # Add smoothed pair mean as a feature (falls back to global_mean)
    def _add_pair_mean(df: pd.DataFrame) -> pd.DataFrame:
        pm = [zone_means.get((int(p), int(d)), float(global_mean)) for p, d in zip(df["pickup_zone"], df["dropoff_zone"]) ]
        df = df.copy()
        df["pair_mean"] = pd.Series(pm, dtype="float32")
        return df

    X_train = pd.concat([X_train.reset_index(drop=True), _add_pair_mean(train)[["pair_mean"]].reset_index(drop=True)], axis=1)
    X_dev = pd.concat([X_dev.reset_index(drop=True), _add_pair_mean(dev)[["pair_mean"]].reset_index(drop=True)], axis=1)
    FEATURES.append("pair_mean")

    print("\nTraining XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    t0 = time.time()
    model.fit(X_train, y_train, verbose=False)
    print(f"  trained in {time.time() - t0:.0f}s")

    preds = model.predict(X_dev)
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")

    # Save model artifact: model + lookup tables + metadata
    artifact = {
        "model": model,
        "zone_pair_means": zone_means,
        "global_mean": float(global_mean),
        "feature_order": FEATURES,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    main()
