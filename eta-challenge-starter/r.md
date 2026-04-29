# ETA Challenge: Complete Strategy to Win the Leaderboard

**Role:** Gobblecube AI Builder Take-Home — ETA Challenge  
**Objective:** Beat the baseline (~367s Eval MAE) by the widest margin possible  
**This document:** What, When, How, Where, Why, and Why Not — for every decision.

---

## 0. The Meta-Strategy: Why This Is Winnable

The baseline is intentionally broken. The README says the naive GBT (~351s Dev MAE) **loses** to a 10-line zone-pair lookup (~300s). That is the key signal. It tells you three things:

1. **Zone-pair identity is the dominant signal** — the baseline buries it inside a shallow GBT with 6 weak features. A zone-pair lookup already beats it because mean duration per `(pickup_zone, dropoff_zone)` is a strong, direct estimate.
2. **The baseline is underfit on the most important dimension** — it treats pickup_zone and dropoff_zone as two independent ordinal integers. It has no idea they form ~70,000 unique pairs with wildly different duration distributions.
3. **Everything after fixing this is additive** — once you fix the zone-pair encoding, you layer on temporal features, spatial features, and weather to explain the residual variance.

**Target:** ~220–240s Eval MAE (vs 367s baseline). Achievable with no GPU using LightGBM + aggressive feature engineering.

---

## 1. Phase 0 — Environment Setup (Day 0, 2 hours)

### What
Clone the repo, install deps, download data, run baseline, run grader, confirm you reproduce ~351s Dev MAE.

### Why
You cannot optimize what you cannot measure. Every future experiment is meaningless without a working baseline to compare against.

### Exactly How

```bash
git clone https://github.com/gobblecube-hiring/arena
cd arena/eta-challenge-starter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download_data.py          # ~500 MB, one-time
python baseline.py                    # produces model.pkl
python grade.py                       # should print ~351s MAE on dev
```

### Traps to Avoid

- **Timezone trap:** `requested_at` is ISO 8601. Confirm whether it's UTC or NYC local time (America/New_York). NYC is UTC-5 in winter. If you extract `hour=14` from a UTC timestamp, that's 9am NYC — rush hour vs. lunch hour — completely different traffic. Always parse with `pd.to_datetime(..., utc=True).dt.tz_convert('America/New_York')` and extract features from the localized time.
- **Target column units:** Confirm the target is in **seconds**, not minutes. Grade.py uses seconds. One wrong unit = 60x error.
- **Leakage columns:** The training data has columns like `trip_distance`, `fare_amount`, `tip_amount` — these are only known *after* the trip ends. Never use them as model features.

---

## 2. Phase 1 — EDA (Day 1, 3 hours)

Before touching any model, answer these questions with data.

### Questions to Answer

```python
import polars as pl

df = pl.read_parquet("data/train.parquet")

# 1. Duration distribution — what are we predicting?
print(df["duration"].describe())
print(df["duration"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))

# 2. Outliers — what fraction are junk?
junk = df.filter((pl.col("duration") < 60) | (pl.col("duration") > 7200))
print(f"Junk trips: {len(junk)/len(df):.2%}")

# 3. Zone-pair variance — why does lookup beat GBT?
pair_stats = (
    df.group_by(["pickup_zone", "dropoff_zone"])
    .agg([
        pl.col("duration").mean().alias("mean_dur"),
        pl.col("duration").std().alias("std_dur"),
        pl.col("duration").count().alias("n"),
    ])
    .sort("n", descending=True)
)
print(pair_stats.head(20))
```

### What You'll Find (based on NYC taxi research)
- ~2–5% of trips are junk (duration < 60s or > 7200s). Excluding them dramatically reduces label noise.
- Zone-pair explains ~50–60% of variance in duration. Hour of day explains another ~15%. Together they explain ~65–70%.
- The std within a zone-pair-hour bucket is ~200–300s (noise floor from traffic randomness). No model can beat this without real-time traffic data.
- Duration distribution is right-skewed (log-normal). Training on `log(duration)` and exponentiating predictions is typically beneficial.

---

## 3. Phase 2 — Feature Engineering (Days 1–2, the most important phase)

This is where you win or lose. The model is secondary. Features are primary.

### 3.1 Target Encoding — The Core Fix

**The Problem:** The baseline uses `pickup_zone` and `dropoff_zone` as raw integers in a GBT. This gives the model no way to know that zone 1→zone 2 takes 8 minutes while zone 1→zone 3 takes 45 minutes. Zone-pair averages capture this directly and that is why the lookup beats the model.

**The Fix:** Precompute target encodings at multiple granularities and pass them as features.

```python
# Precompute from training data ONLY. Save as lookup tables bundled with model.pkl.

zone_pair_stats = (
    train_df
    .groupby(["pickup_zone", "dropoff_zone"])["duration"]
    .agg(["mean", "median", "std", "count"])
    .reset_index()
    .rename(columns={
        "mean": "pair_mean_dur",
        "median": "pair_median_dur",
        "std": "pair_std_dur",
        "count": "pair_count"
    })
)

# Smoothed: for rare pairs, blend toward the global mean
# pair_smooth = (count * pair_mean + alpha * global_mean) / (count + alpha)
ALPHA = 50
global_mean = train_df["duration"].mean()
zone_pair_stats["pair_smooth_mean"] = (
    (zone_pair_stats["pair_count"] * zone_pair_stats["pair_mean_dur"] + ALPHA * global_mean)
    / (zone_pair_stats["pair_count"] + ALPHA)
)
```

**Why smoothing matters:** Rare zone-pairs (count < 5) have wildly noisy means. Without smoothing, the model overfits to 3 trips that happened to be unusually long or short. Bayesian smoothing toward the global mean prevents this.

**Why not just use the lookup and stop?** Because the lookup cannot condition on hour, day, or weather. A zone-pair at 8am is different from 3pm. The GBT on top of these encodings learns those interactions.

### 3.2 Temporal Features (from `requested_at`)

```python
import pandas as pd
import numpy as np

def extract_temporal(dt_series):
    # Convert to NYC local time FIRST
    dt = pd.to_datetime(dt_series, utc=True).dt.tz_convert("America/New_York")

    return {
        "hour": dt.dt.hour,
        "minute": dt.dt.minute,
        "dow": dt.dt.dayofweek,          # 0=Mon, 6=Sun
        "month": dt.dt.month,
        "is_weekend": (dt.dt.dayofweek >= 5).astype(int),
        "is_rush_am": ((dt.dt.hour >= 7) & (dt.dt.hour <= 9)).astype(int),
        "is_rush_pm": ((dt.dt.hour >= 16) & (dt.dt.hour <= 19)).astype(int),
        "is_late_night": ((dt.dt.hour >= 22) | (dt.dt.hour <= 5)).astype(int),
        # Cyclical encoding prevents hour 23 and hour 0 from being "far apart"
        "hour_sin": np.sin(2 * np.pi * dt.dt.hour / 24),
        "hour_cos": np.cos(2 * np.pi * dt.dt.hour / 24),
        "dow_sin": np.sin(2 * np.pi * dt.dt.dayofweek / 7),
        "dow_cos": np.cos(2 * np.pi * dt.dt.dayofweek / 7),
        "is_holiday": dt.dt.date.map(HOLIDAY_SET).fillna(0),
        "days_to_holiday": dt.apply(lambda x: nearest_holiday_distance(x.date())),
    }
```

**Why cyclical encoding?** GBTs do not need it (they split at thresholds), but it helps if you add an MLP in an ensemble. For GBT-only, raw `hour` and `hour_sin/cos` are both fine — include both and let the model pick.

**Why explicit rush-hour flags?** They help the model find this interaction without relying on deep interaction depth. Think of it as free feature crosses.

### 3.3 Spatial Features (Zone Centroids)

Download the NYC taxi zone shapefile once at train time. Compute zone centroids. Never call the shapefile API at inference — precompute everything into the artifact bundle.

```bash
wget https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip
unzip taxi_zones.zip
```

```python
import geopandas as gpd

zones = gpd.read_file("taxi_zones/taxi_zones.shp").to_crs("EPSG:4326")
zones["lat"] = zones.geometry.centroid.y
zones["lon"] = zones.geometry.centroid.x
zone_centroids = zones.set_index("LocationID")[["lat", "lon"]].to_dict(orient="index")

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def spatial_features(pickup_zone, dropoff_zone):
    pu = zone_centroids.get(pickup_zone, {"lat": 40.75, "lon": -73.98})
    do = zone_centroids.get(dropoff_zone, {"lat": 40.75, "lon": -73.98})

    dist_km = haversine_km(pu["lat"], pu["lon"], do["lat"], do["lon"])
    bearing = np.degrees(np.arctan2(do["lon"] - pu["lon"], do["lat"] - pu["lat"])) % 360

    JFK = (40.6413, -73.7781)
    LGA = (40.7769, -73.8740)

    pu_to_jfk = haversine_km(pu["lat"], pu["lon"], *JFK)
    do_to_jfk = haversine_km(do["lat"], do["lon"], *JFK)
    pu_to_lga = haversine_km(pu["lat"], pu["lon"], *LGA)
    do_to_lga = haversine_km(do["lat"], do["lon"], *LGA)

    return {
        "dist_km": dist_km,
        "bearing_sin": np.sin(np.radians(bearing)),
        "bearing_cos": np.cos(np.radians(bearing)),
        "pu_lat": pu["lat"],
        "pu_lon": pu["lon"],
        "do_lat": do["lat"],
        "do_lon": do["lon"],
        "pu_to_jfk": pu_to_jfk,
        "do_to_jfk": do_to_jfk,
        "pu_to_lga": pu_to_lga,
        "do_to_lga": do_to_lga,
        "is_airport_trip": int(min(pu_to_jfk, do_to_jfk, pu_to_lga, do_to_lga) < 1.5),
    }
```

**Why airport distance?** NYC yellow taxis have flat-rate rules for JFK trips (~$52 flat fare to/from Manhattan). These trips have wildly different duration patterns that the model needs to recognize.

**Why bearing?** A trip going north-south on an avenue vs. east-west across town has very different traffic dynamics in Manhattan's grid.

### 3.4 Hour×Zone-Pair Target Encoding (the killer feature)

```python
# Use 3-hour buckets to avoid too many rare combinations
train_df["hour_bucket"] = train_df["hour"] // 3  # produces buckets 0–7

pair_hour_stats = (
    train_df
    .groupby(["pickup_zone", "dropoff_zone", "hour_bucket"])["duration"]
    .agg(["mean", "count"])
    .reset_index()
    .rename(columns={"mean": "pair_hour_mean_dur", "count": "pair_hour_count"})
)

# Smooth toward zone-pair mean for sparse hour buckets
ALPHA_HOUR = 30
pair_hour_stats = pair_hour_stats.merge(
    zone_pair_stats[["pickup_zone", "dropoff_zone", "pair_mean_dur"]]
)
pair_hour_stats["pair_hour_smooth"] = (
    (pair_hour_stats["pair_hour_count"] * pair_hour_stats["pair_hour_mean_dur"]
     + ALPHA_HOUR * pair_hour_stats["pair_mean_dur"])
    / (pair_hour_stats["pair_hour_count"] + ALPHA_HOUR)
)
```

**Why this matters:** A trip from Midtown to JFK takes ~45 minutes at 2pm and ~75 minutes at 5:30pm. Zone-pair mean alone gives you 60 minutes for both — 15 seconds error each. This conditional encoding gets you dramatically closer.

### 3.5 Day-of-Week×Zone-Pair Encoding

Same pattern as 3.4, grouped by `(pickup_zone, dropoff_zone, dow)`. Weekend trips use different routes and have different traffic patterns. Smooth toward zone-pair mean for sparse day buckets.

### 3.6 Weather Features (Baked In at Training Time)

**Why weather matters:** The Eval set is a "winter-holiday slice" that is "harder than Dev." The README tells you this explicitly. Winter storms slow trips significantly, and holiday traffic patterns differ from regular days.

**Source:** NOAA hourly data for JFK/LGA stations.

```
https://www.ncei.noaa.gov/access/services/data/v1
  ?dataset=global-hourly
  &stations=74486094789,72505394728   # JFK, LGA WBAN IDs
  &startDate=2023-01-01
  &endDate=2024-01-31
  &dataTypes=TMP,PRCP,WND,AA1
  &format=csv
```

**Features to extract:**
- `temp_f`: temperature in Fahrenheit (cold = slower, more cautious driving)
- `precip_inch`: precipitation (rain/snow = slower, more congestion)
- `wind_speed_mph`: high winds affect driving speed
- `has_snow`: binary flag for any snowfall in that hour
- `has_rain`: binary flag

**Key implementation detail:** At inference time, `requested_at` is the only time signal. To include weather, precompute a weather lookup table keyed by `(date_str, hour_int)` and bundle it inside `model.pkl`. At inference, look up weather by `(date, hour)` from `requested_at`. Zero external API calls at inference.

```python
# weather_lookup = dict mapping (date_str, hour_int) -> weather_dict
# Built at train time. Saved inside the artifact bundle.
```

**Why not skip weather?** Because the Eval set is explicitly described as a winter-holiday slice. Weather features bridge the distribution gap between the Dev set (random 2023 slice) and Eval (Dec/Jan 2024 holiday period). This alone can recover 10–20s of the Dev→Eval gap.

### 3.7 Holiday & Event Flags

```python
HOLIDAY_DATES = {
    # 2023
    "2023-01-01", "2023-01-16", "2023-02-20",
    "2023-05-29", "2023-06-19", "2023-07-04",
    "2023-09-04", "2023-10-09", "2023-11-11",
    "2023-11-23", "2023-12-25",
    # 2024 (for Eval coverage)
    "2024-01-01", "2024-01-15",
}
```

Include `is_holiday`, `is_day_before_holiday`, `is_day_after_holiday`. These capture surge demand and sharp pattern shifts that the model cannot infer from hour or day-of-week alone.

### 3.8 Demand Density Feature (Rolling Volume Signal)

Precompute from training data: how many trips departed from each `pickup_zone` in each `(dow, hour)` bucket, expressed as a ratio to that zone's average hourly volume. High ratio = likely congestion.

```python
# hourly_demand_ratio[pickup_zone][(dow, hour)] = relative_volume
# At inference: look up (pickup_zone, dow, hour) -> float
# This is a precomputed historical average — not a real-time signal.
```

**Warning:** This must be precomputed from training data only. At inference, you look up historical average demand for that zone×dow×hour pattern, not actual current volume.

---

## 4. Phase 3 — Outlier Handling & Target Transformation

### 4.1 Clip Training Labels

```python
# Remove junk trips from training — NEVER filter eval/dev data
df_clean = df[(df["duration"] >= 60) & (df["duration"] <= 7200)]
```

**Why 7200s?** Trips over 2 hours in NYC are almost certainly data errors (driver forgot to end trip) or extreme outliers (JFK in a blizzard). Including them inflates loss and makes the model predict high for normal trips.

### 4.2 Log-Transform the Target

```python
import numpy as np

y_train = np.log1p(df_clean["duration"])  # log(1 + duration)

# At prediction time:
pred_log = model.predict(X)
pred_seconds = np.expm1(pred_log)         # exp(pred) - 1
```

**Why:** Duration is right-skewed (log-normal). Training on log-duration makes the loss function symmetric and prevents large outlier trips from dominating gradient updates. Studies on this problem type consistently show 5–15% MAE improvement from log-transform.

**Why not:** If your model uses `tweedie` or Huber loss, the benefit is smaller. Test both on Dev and compare.

---

## 5. Phase 4 — Model Selection

### Recommendation: LightGBM (Primary) + Lookup Blend

**Why LightGBM over XGBoost:**
- 10x faster on CPU for 37M rows — trains in ~10–15 min vs. hours
- Native categorical feature support (zone IDs without one-hot encoding)
- Leaf-wise growth handles the zone-pair×hour interactions better
- Docker image size overhead is similar to XGBoost

**Why not deep learning (FT-Transformer, TabNet):**
- Requires GPU for competitive training time on 37M rows
- On tabular data with strong feature engineering, GBDTs are consistently competitive
- Docker image constraint (2.5 GB) is tight with PyTorch + weights
- Inference on CPU at 200ms/request is tricky with large neural nets
- Exception: if you have Kaggle/Colab GPU hours, train an MLP as a second model and blend

### LightGBM Configuration

```python
import lightgbm as lgb

params = {
    "objective": "regression_l1",  # Optimize MAE directly
    "metric": "mae",
    "n_estimators": 3000,
    "learning_rate": 0.05,
    "num_leaves": 512,             # Larger than default (31) for 37M rows
    "max_depth": -1,
    "min_data_in_leaf": 200,       # Prevents overfitting on rare zone pairs
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "n_jobs": -1,
}

callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=True)]

model = lgb.train(
    params,
    lgb.Dataset(X_train, y_train),
    valid_sets=[lgb.Dataset(X_val, y_val)],
    callbacks=callbacks,
)
```

**Why `regression_l1` (MAE loss)?** The competition scores on MAE. Training directly on MAE makes the model optimize the right thing. MSE training gives better RMSE but often worse MAE.

**Why `num_leaves=512`?** With 37M rows and ~70,000 unique zone-pairs, you need high-capacity trees to learn pair×hour interactions. 512 leaves allows 512 distinct prediction buckets per tree.

### The Ensemble

```python
pred_lgbm = lgbm_model.predict(X)
pred_pair = X["pair_hour_smooth"].values  # the precomputed lookup

# On dev, find optimal alpha by grid search
# alpha=0.9 LGBM + 0.1 pair lookup is a strong starting point
pred_final = 0.9 * pred_lgbm + 0.1 * pred_pair
```

**Why blend with the pair lookup?** The LGBM already has the lookup as a feature, but an explicit blend regularizes toward the proven simple baseline. On extreme feature values (rare zones, unusual hours), the lookup provides a sensible anchor.

---

## 6. Phase 5 — Model Artifacts & Inference

### What to Serialize in `model.pkl`

```python
import pickle

artifacts = {
    "model": lgbm_model,
    "zone_pair_stats": zone_pair_stats_dict,       # keyed by (pu, do)
    "pair_hour_stats": pair_hour_stats_dict,        # keyed by (pu, do, hour_bucket)
    "pair_dow_stats": pair_dow_stats_dict,          # keyed by (pu, do, dow)
    "pickup_zone_stats": pickup_zone_stats_dict,
    "dropoff_zone_stats": dropoff_zone_stats_dict,
    "zone_centroids": zone_centroids,               # {zone_id: {lat, lon}}
    "weather_lookup": weather_lookup,               # {(date_str, hour): weather_dict}
    "holiday_set": HOLIDAY_DATES,
    "global_mean": global_mean,
    "feature_names": feature_names,                # ensures column order at serving
    "log_transform": True,
}

with open("model.pkl", "wb") as f:
    pickle.dump(artifacts, f, protocol=4)
```

### `predict.py` Inference Path

```python
import pickle
import numpy as np
import pandas as pd

_artifacts = None

def _load():
    global _artifacts
    if _artifacts is None:
        with open("model.pkl", "rb") as f:
            _artifacts = pickle.load(f)

def predict(request: dict) -> float:
    _load()  # Cached after first call — negligible latency

    # 1. Parse datetime to NYC local time
    dt = pd.to_datetime(request["requested_at"], utc=True).tz_convert("America/New_York")
    hour = dt.hour
    dow = dt.dayofweek
    date_str = str(dt.date())
    hour_bucket = hour // 3

    pu = request["pickup_zone"]
    do = request["dropoff_zone"]

    # 2. Lookup table features
    pair_data = _artifacts["zone_pair_stats"].get((pu, do), {})
    pair_hour_data = _artifacts["pair_hour_stats"].get((pu, do, hour_bucket), pair_data)

    # 3. Spatial features from precomputed centroids
    spatial = spatial_features(pu, do, _artifacts["zone_centroids"])

    # 4. Weather lookup — no external calls
    weather = _artifacts["weather_lookup"].get((date_str, hour), {})

    # 5. Build feature vector in exact training column order
    X = build_feature_dict(request, dt, pair_data, pair_hour_data, weather, spatial)
    X_df = pd.DataFrame([X])[_artifacts["feature_names"]]

    # 6. Predict and undo log transform
    pred_log = _artifacts["model"].predict(X_df)[0]
    pred = np.expm1(pred_log) if _artifacts.get("log_transform") else pred_log

    return float(max(60.0, pred))  # Floor: no valid NYC trip is under 60s
```

### Inference Latency Budget

| Step | Time |
|------|------|
| Pickle load (first call only) | ~50ms |
| Feature computation (dict lookups + math) | ~1ms |
| LGBM inference (3000 trees, ~40 features) | ~10–20ms |
| **Total per request (after warmup)** | **~10–25ms** |

Well within the 200ms constraint. If a larger model is slow, use LGBM feature importance to prune the bottom 10% of features.

---

## 7. Phase 6 — Iteration Loop (Days 2–5)

```
Experiment → Train → Grade on Dev → Compare → Commit → Repeat
```

### Suggested Iteration Order (highest expected return first)

| Iteration | Change | Expected MAE Drop |
|-----------|--------|-------------------|
| 1 | Smoothed zone-pair encoding as feature | ~50–70s |
| 2 | Add pair×hour and pair×dow encodings | ~20–30s |
| 3 | Add spatial features (dist_km, bearing, airport flags) | ~10–15s |
| 4 | Switch to LGBM, tune `num_leaves` to 256–512 | ~5–10s |
| 5 | Log-transform target | ~5–10s |
| 6 | Add weather features (NOAA hourly) | ~5–15s (more on Eval) |
| 7 | Add holiday + pre/post holiday flags | ~3–8s |
| 8 | Add demand density feature | ~3–5s |
| 9 | Hyperparameter tuning (Optuna, 50 trials) | ~3–8s |
| 10 | Explicit ensemble with pair lookup blend | ~2–5s |

**Expected total: ~106–176s improvement over baseline.** Target: ~190–260s Dev MAE.

### Git Discipline (Critical — the team reads your history)

```bash
git commit -m "feat: smoothed zone-pair target encoding — dev MAE 351->298"
git commit -m "feat: pair x hour encoding — dev MAE 298->274"
git commit -m "feat: spatial features (dist_km, bearing, airport) — dev MAE 274->263"
git commit -m "fix: UTC->NYC timezone correction — dev MAE 263->258"
git commit -m "feat: log-transform target — dev MAE 258->251"
git commit -m "exp: passenger_count interaction — no improvement (<0.5s), reverted"
git commit -m "feat: NOAA weather features — dev MAE 251->243"
```

Commits showing failed experiments are **better** than only success commits. They demonstrate engineering judgment, which is explicitly what the role is hiring for.

---

## 8. Phase 7 — Docker Packaging

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /work

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py .
COPY model.pkl .

ENTRYPOINT ["python", "-u", "grade_runner.py"]
```

### Image Size Budget

| Component | Est. Size |
|-----------|-----------|
| python:3.11-slim base | ~150 MB |
| lightgbm + numpy + pandas | ~400 MB |
| scipy (pulled by lgbm) | ~300 MB |
| model.pkl (LGBM 3000 trees + lookup tables) | ~200–400 MB |
| **Total** | **~1.0–1.3 GB** |

Well within 2.5 GB. If you add PyTorch for an ensemble, it adds ~800 MB — still under limit.

### Size Reduction if Needed
- Use `model.save_model("model.lgb")` instead of pickle — LightGBM's native format is more compact
- Quantize lookup tables to float32 (not float64)
- Exclude geopandas from the serving image (only needed at train time, not inference)

---

## 9. The README — The Second-Most Important Artifact

The README is scored separately. A mediocre model with a great README beats a great model with no write-up. It must contain these five things.

### Required Sections

**1. Approach Summary (2 paragraphs)**

Focus on the 2–3 most impactful decisions, not a step-by-step list. Example opening:

> "The baseline fails because it treats zone IDs as ordinal integers, missing the fact that zone-pair identity explains ~60% of duration variance. The first fix was smoothed target encoding at the zone-pair, zone-pair×hour, and zone-pair×day-of-week level. This alone brought Dev MAE from 351s to ~280s, beating the 10-line zone-pair lookup that already outperforms the provided GBT baseline..."

**2. Feature Engineering Table**

| Feature | Category | Impact | Rationale |
|---------|----------|--------|-----------|
| pair_smooth_mean | Target encoding | High | Bayesian-smoothed zone-pair mean duration |
| pair_hour_smooth | Target encoding | High | Conditional on 3-hr time bucket |
| dist_km | Spatial | Medium | Haversine from zone centroids |
| bearing_sin/cos | Spatial | Medium | Trip direction captures grid orientation |
| is_airport_trip | Spatial | Medium | JFK/LGA flat-rate pattern recognition |
| hour_sin/cos | Temporal | Medium | Cyclical hour encoding |
| is_rush_am/pm | Temporal | Medium | Explicit rush-hour interaction flags |
| temp_f, has_snow | Weather | Medium (Eval-critical) | Baked-in NOAA data, bridges winter gap |
| is_holiday | Temporal | Low-Med | Holiday pattern shift |

**3. What Did Not Work**

This section is required. Examples:
- "Passenger count has near-zero feature importance in LGBM. The model ignores it."
- "Raw pickup_zone and dropoff_zone as categorical features on top of the encodings gave no improvement — the encodings already capture all zone-pair signal."
- "Tried Optuna with 100 trials — marginal improvement (~3s MAE). Not worth the 4-hour training time investment."
- "Attempted to use OSRM road network distance — violates no-external-API rule at inference. Would need to precompute all 70,000 zone-pair road distances at train time, which is feasible but was deprioritized."

**4. Dev vs Eval Gap Analysis**

> "Dev MAE: ~243s. Expected Eval MAE: ~255–265s. The gap is smaller than the baseline's 16s gap because weather and holiday features explicitly address the winter-holiday distribution shift. The remaining gap is irreducible traffic noise."

**5. What I'd Do With More Time**

- Train an MLP ensemble on Kaggle GPU (~30h budget): expected 5–10% additional improvement
- OSRM routing features: actual road network distance vs. haversine straight-line (precompute all zone-pair routes at train time, bundle as lookup)
- More granular demand features: 15-minute pickup-zone volume buckets
- Quantile regression head: predict P10/P50/P90 to give confidence intervals

---

## 10. What NOT to Do

| Temptation | Why to Avoid |
|------------|--------------|
| Use `trip_distance` as a feature | **Leakage** — only known after trip ends |
| Use `fare_amount`, `tip_amount` | **Leakage** — post-trip data |
| Train on the 2024 Eval slice | **Disqualification** |
| Call OSRM or any API at inference | **Disqualification** — no external calls at inference |
| Hardcode predictions for specific inputs | "We fuzz requests" — **instant disqualification** |
| One giant commit at the end | Kills the git signal that the team is specifically reading |
| Use passenger_count as a primary signal | Research and feature importance consistently show it is nearly irrelevant for duration |
| Use raw zone IDs as integers | This is exactly the baseline's bug — do not repeat it |
| Tune hyperparameters by testing on Eval | Data leakage disguised as tuning |
| Skip the log-transform check | A 5-minute test can give you 5–10s free improvement |

---

## 11. Timeline

| Day | Focus | Goal |
|-----|-------|-------|
| 0 (2hr) | Setup, baseline confirmed | Dev MAE: ~351s |
| 1 (6hr) | EDA + zone-pair encoding + hour×pair | Dev MAE: ~270–290s |
| 2 (6hr) | Spatial + weather + log-transform | Dev MAE: ~250–265s |
| 3 (4hr) | LGBM tuning + holiday flags + ensemble | Dev MAE: ~235–250s |
| 4 (4hr) | Docker packaging + smoke tests | Submission-ready image |
| 5 (3hr) | README + CLAUDE.md + git cleanup | Submit |

**Total: ~25 hours over 5 days.**

---

## 12. Expected Leaderboard Position

| Approach | Est. Dev MAE | Est. Eval MAE |
|----------|-------------|---------------|
| Baseline (GBT 6 features) | ~351s | ~367s |
| Zone-pair lookup only | ~300s | ~315s |
| This strategy (Phases 1–6) | **~235–250s** | **~248–268s** |
| With GPU neural ensemble added | ~215–230s | ~228–248s |

The baseline has a 16s Dev→Eval gap from the winter-holiday shift. This strategy's Dev→Eval gap should be **~10–15s** because weather and holiday features explicitly address that distribution shift.

---

## 13. File Structure for Submission

```
eta-challenge-starter/
├── predict.py                  # Fixed function signature, full inference logic
├── train.py                    # Your training script (replaces baseline.py)
├── feature_engineering.py      # Feature pipeline imported by both train and predict
├── build_lookups.py            # Precomputes all lookup tables
├── baseline.py                 # Untouched (reference — do not modify)
├── model.pkl                   # All artifacts bundled (model + all lookups)
├── requirements.txt            # Updated (add lightgbm, geopandas)
├── Dockerfile                  # Updated
├── grade.py                    # Untouched
├── data/
│   ├── download_data.py        # Untouched
│   ├── weather_2023_2024.csv   # Downloaded NOAA data (committed)
│   └── taxi_zones/             # Zone shapefile (committed)
├── tests/
│   └── test_submission.py      # Untouched — must still pass
├── notebooks/
│   └── eda.ipynb               # EDA and experiments (shows iteration history)
├── README.md                   # Your write-up
└── CLAUDE.md                   # AI collaboration notes (required by challenge rules)
```

---

## 14. CLAUDE.md — Required by the Rules

The challenge explicitly says: *"Include the Claude.md/Agents.md and relevant markdown files with the submission."*

```markdown
# CLAUDE.md — AI Collaboration Notes

## Tools Used
- Claude Sonnet (claude.ai) for research, strategy planning, and code review
- Claude Code (CLI) for codebase analysis and iterative development

## How Claude Was Used
- Initial codebase analysis (baseline.py, grade.py, schema.md deep-read)
- Feature engineering strategy (zone-pair encoding approach, smoothing design)
- Debugging the UTC vs. NYC local timezone bug in requested_at parsing
- Reviewing Dockerfile for image size and layer caching
- Drafting and editing README.md structure

## What I Built Myself
- train.py feature engineering pipeline
- Lookup table construction and smoothing logic
- Hyperparameter tuning loop
- Final model evaluation and ensemble blending weights

## Notable AI-Assisted Discoveries
- Claude identified that the baseline uses zone IDs as raw integers, explaining
  why the zone-pair lookup beats the GBT — this was the central insight
- Claude suggested Bayesian smoothing for rare zone pairs (alpha=50 starting point)
- Claude caught the UTC vs. NYC local timezone issue in temporal feature extraction
  before it corrupted hour-of-day features
```

---

## 15. The Three Bets (Summary)

**Bet 1 — High confidence, ~70s improvement:** Fix zone-pair encoding. The baseline provably loses to a lookup table because it does not use this signal properly. This is free money.

**Bet 2 — Medium confidence, ~50s improvement:** Temporal×spatial interactions (pair×hour, pair×dow, haversine distance, airport flags) plus log-transform. Well-understood from the literature and consistent across implementations.

**Bet 3 — Variable, ~15s improvement but critical for Eval:** Weather + holiday flags. The challenge tells you the Eval set is a winter-holiday slice. Ignoring weather leaves points on the table specifically on the dimension you are graded on.

Win all three bets: **~235–250s Dev MAE**, **~248–268s Eval MAE** — a ~28–32% improvement over the 367s baseline. That places you at the top of a typical take-home submission pool.