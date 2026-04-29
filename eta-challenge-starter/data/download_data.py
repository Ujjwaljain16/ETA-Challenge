#!/usr/bin/env python
"""One-time download & cleanup of NYC TLC 2023 yellow-taxi data.

Produces:
    data/train.parquet       -- 11.5 months of 2023, ~37M trips after cleaning
    data/dev.parquet         -- last 2 weeks of 2023, ~1M trips (for local grading)
    data/sample_1M.parquet   -- 1M-row subset of train for fast iteration

The held-out Eval set (a 2024 slice) is kept by Gobblecube and never distributed.

Takes ~5 minutes on a fast connection, ~20 minutes on a slow one.
"""

from __future__ import annotations

import random
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]

DATA_DIR = Path(__file__).parent
RAW_DIR = DATA_DIR / "raw"

CUTOFF = pd.Timestamp("2023-12-18")   # dev = last ~2 weeks of Dec
SAMPLE_SIZE = 1_000_000


def download_month(yyyymm: str) -> Path:
    RAW_DIR.mkdir(exist_ok=True)
    url = f"{BASE_URL}/yellow_tripdata_{yyyymm}.parquet"
    out = RAW_DIR / f"yellow_{yyyymm}.parquet"
    if out.exists():
        print(f"  cached   {out.name}")
        return out
    print(f"  fetching {url}")
    urlretrieve(url, out)
    return out


OUTPUT_COLUMNS = [
    "pickup_zone",
    "dropoff_zone",
    "requested_at",
    "passenger_count",
    "duration_seconds",
]


def clean_chunk(df: pd.DataFrame) -> pd.DataFrame:
    duration = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    clean_df = pd.DataFrame({
        "pickup_zone": df["PULocationID"].astype("int32"),
        "dropoff_zone": df["DOLocationID"].astype("int32"),
        "requested_at": df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "passenger_count": df["passenger_count"].fillna(1).astype("int8"),
        "duration_seconds": duration.astype("float64"),
        "_ts": df["tpep_pickup_datetime"],
    })

    mask = (
        (clean_df["duration_seconds"] >= 30)
        & (clean_df["duration_seconds"] <= 3 * 3600)
        & (clean_df["pickup_zone"].between(1, 265))
        & (clean_df["dropoff_zone"].between(1, 265))
        & (clean_df["_ts"].dt.year == 2023)
    )
    return clean_df.loc[mask, [*OUTPUT_COLUMNS, "_ts"]].reset_index(drop=True)


def _write_parquet_frame(writer: pq.ParquetWriter | None, path: Path, df: pd.DataFrame) -> pq.ParquetWriter:
    table = pa.Table.from_pandas(df[OUTPUT_COLUMNS], preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(path, table.schema)
    writer.write_table(table)
    return writer


def _reservoir_add(sample: list[dict], row: dict, seen: int) -> None:
    if len(sample) < SAMPLE_SIZE:
        sample.append(row)
        return
    j = random.randint(0, seen - 1)
    if j < SAMPLE_SIZE:
        sample[j] = row


def main() -> None:
    print("Step 1: download monthly parquets")
    paths = [download_month(m) for m in MONTHS]

    print("\nStep 2: clean & combine")
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    sample_path = DATA_DIR / "sample_1M.parquet"

    for output_path in (train_path, dev_path, sample_path):
        if output_path.exists():
            output_path.unlink()

    train_writer: pq.ParquetWriter | None = None
    dev_writer: pq.ParquetWriter | None = None
    train_count = 0
    dev_count = 0
    cleaned_count = 0
    train_seen = 0
    reservoir: list[dict] = []
    random.seed(42)

    for path in paths:
        parquet_file = pq.ParquetFile(path)
        file_train = 0
        file_dev = 0
        for batch in parquet_file.iter_batches(
            batch_size=250_000,
            columns=[
                "tpep_pickup_datetime",
                "tpep_dropoff_datetime",
                "PULocationID",
                "DOLocationID",
                "passenger_count",
            ],
        ):
            chunk = batch.to_pandas()
            clean_df = clean_chunk(chunk)
            cleaned_count += len(clean_df)

            train_df = clean_df[clean_df["_ts"] < CUTOFF].drop(columns=["_ts"])
            dev_df = clean_df[clean_df["_ts"] >= CUTOFF].drop(columns=["_ts"])

            if not train_df.empty:
                train_writer = _write_parquet_frame(train_writer, train_path, train_df)
                train_count += len(train_df)
                file_train += len(train_df)
                for row in train_df[OUTPUT_COLUMNS].to_dict("records"):
                    train_seen += 1
                    _reservoir_add(reservoir, row, train_seen)

            if not dev_df.empty:
                dev_writer = _write_parquet_frame(dev_writer, dev_path, dev_df)
                dev_count += len(dev_df)
                file_dev += len(dev_df)

        print(f"  processed {path.name}: train={file_train:,}, dev={file_dev:,}")

    if train_writer is not None:
        train_writer.close()
    if dev_writer is not None:
        dev_writer.close()

    print(f"  cleaned: {cleaned_count:,} trips")
    print("\nStep 3: train/dev split")
    print(f"  train.parquet: {train_count:,} rows")
    print(f"  dev.parquet:   {dev_count:,} rows")

    print("\nStep 4: 1M-row training sample")
    pd.DataFrame(reservoir, columns=OUTPUT_COLUMNS).to_parquet(
        sample_path, index=False
    )
    print(f"  sample_1M.parquet: {len(reservoir):,} rows")

    print("\nDone. Next: `python baseline.py`")


if __name__ == "__main__":
    main()
