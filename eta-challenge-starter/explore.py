import pandas as pd
import numpy as np
from pathlib import Path
import sys
import random

import pyarrow.parquet as pq

TRAIN_PATH = Path("data/train.parquet")
DEV_PATH = Path("data/dev.parquet")
SAMPLE_SIZE = 50_000


def build_lookup(train_path: Path) -> tuple[float, dict[tuple[int, int], float]]:
    sums: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], int] = {}
    total = 0.0
    total_count = 0

    parquet_file = pq.ParquetFile(train_path)
    for batch in parquet_file.iter_batches(
        batch_size=250_000,
        columns=["pickup_zone", "dropoff_zone", "duration_seconds"],
    ):
        chunk = batch.to_pandas()
        grouped = chunk.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"].agg(["sum", "count"])
        for (pickup_zone, dropoff_zone), row in grouped.iterrows():
            key = (int(pickup_zone), int(dropoff_zone))
            sums[key] = sums.get(key, 0.0) + float(row["sum"])
            counts[key] = counts.get(key, 0) + int(row["count"])
        total += float(chunk["duration_seconds"].sum())
        total_count += int(len(chunk))

    zone_means = {key: sums[key] / counts[key] for key in sums}
    global_mean = total / total_count
    return global_mean, zone_means


def reservoir_sample_dev(dev_path: Path, sample_size: int) -> pd.DataFrame:
    reservoir: list[dict] = []
    seen = 0
    parquet_file = pq.ParquetFile(dev_path)
    for batch in parquet_file.iter_batches(
        batch_size=250_000,
        columns=["pickup_zone", "dropoff_zone", "requested_at", "passenger_count", "duration_seconds"],
    ):
        chunk = batch.to_pandas()
        for row in chunk.to_dict("records"):
            seen += 1
            if len(reservoir) < sample_size:
                reservoir.append(row)
            else:
                j = random.randint(0, seen - 1)
                if j < sample_size:
                    reservoir[j] = row
    return pd.DataFrame(reservoir)


global_mean, zone_means = build_lookup(TRAIN_PATH)

def predict_lookup(row):
    return zone_means.get((row["pickup_zone"], row["dropoff_zone"]), global_mean)

random.seed(42)
sample = reservoir_sample_dev(DEV_PATH, SAMPLE_SIZE)
preds = sample.apply(predict_lookup, axis=1)
mae = np.mean(np.abs(preds.values - sample["duration_seconds"].values))
message = f"Zone-pair lookup MAE: {mae:.1f}s"
print(message, flush=True)
print(message, file=sys.stderr, flush=True)
Path("explore_result.txt").write_text(message + "\n", encoding="utf-8")