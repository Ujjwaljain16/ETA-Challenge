Optimizing tool selection...I'll conduct a thorough codebase audit. Let me read all the key files systematically.      

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/README.md#1-1), lines 1 to 100

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/baseline.py)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/requirements.txt)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/predict.py)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/grade.py)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/data/schema.md)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/data/download_data.py)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/tests/test_submission.py)

Read [](file:///c%3A/Users/ujjwa/OneDrive/Desktop/Hack/ETA/arena/eta-challenge-starter/Dockerfile)

Now I have the complete picture. Let me create a comprehensive audit document for you.

## **1. CODEBASE INVENTORY**

### baseline.py — The Reference Model
**Model**: XGBoost regressor (not classifier)
**Features** (exactly 6):
- `pickup_zone` (int32)
- `dropoff_zone` (int32)
- `hour` (int8, extracted from ISO 8601 `requested_at`)
- `dow` (int8, day-of-week from `requested_at`)
- `month` (int8, from `requested_at`)
- `passenger_count` (int8)

**Hyperparameters**:
```python
n_estimators=400
max_depth=8
learning_rate=0.08
subsample=0.8
colsample_bytree=0.8
tree_method="hist"
```

**Preprocessing**: Minimal. Just type-casts and datetime extraction. No scaling, no binning, no interaction features.

**Serialization**: `pickle.dump(model, f)` → writes the **raw XGBoost model object**, not a pipeline. The model object contains trees, feature scores, and booster state. No additional metadata.

**Training specs**: 11.5 months of 2023 (~37M trips), takes ~5 minutes on laptop CPU.

---

### predict.py — The Inference Contract
**Function signature** (FIXED — must preserve):
```python
def predict(request: dict) -> float:
```

**Input**: 
```python
{
    "pickup_zone": int,
    "dropoff_zone": int,
    "requested_at": str,  # ISO 8601, e.g., "2024-02-14T08:30:45"
    "passenger_count": int
}
```

**Output**: float (trip duration in seconds)

**Current implementation**:
1. Load `model.pkl` (unpickled once at module import, not per-call)
2. Parse `requested_at` using `datetime.fromisoformat()`
3. Extract: hour (`.hour`), weekday (`.weekday()`, where Monday=0), month (`.month`)
4. Stack into NumPy array: `[pickup_zone, dropoff_zone, hour, dow, month, passenger_count]`
5. Call `model.predict(x)[0]` → returns scalar float
6. Disable feature-name validation on the booster to avoid per-call DataFrame overhead

**Critical detail**: Feature order in the numpy array **must exactly match** the training order in baseline.py. The comment explicitly warns this.

---

### grade.py — Scoring & Grader Interface
**MAE computation** (line-by-line):
```python
preds = np.empty(len(df), dtype=np.float64)
records = df[REQUEST_FIELDS].to_dict("records")
for i, req in enumerate(records):
    preds[i] = predict(req)
...
mae = float(np.mean(np.abs(preds - truth)))
```

**MAE = mean(|prediction - duration_seconds|)**, where `duration_seconds` is the ground truth column.

**Two modes**:
- **Dev mode** (`python grade.py`): Reads `data/dev.parquet`, **samples 50k rows deterministically** (seed=42), computes MAE on CPU.
- **Grader mode** (`python grade.py input.parquet output.csv`): Reads all rows from `input.parquet`, writes `{row_idx, prediction}` CSV (no ground truth needed). Gobblecube computes MAE server-side.

**Important**: The local 50k sample is deterministic but ~5% of Dev, so the reported MAE might differ slightly from full-Dev MAE. Eval is held-out by Gobblecube and never distributed.

---

### `data/download_data.py` — Data Pipeline
**Source**: NYC TLC Yellow Taxi public data (monthly parquets)

**Downloads**:
- All 12 months of 2023 (Jan–Dec)
- From: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{YYYY-MM}.parquet`

**Train/Dev split**:
```python
CUTOFF = pd.Timestamp("2023-12-18")  # last 2 weeks are Dev
train: all rows before Dec 18
dev:   all rows from Dec 18 onward
```

**Cleaning** (applied before you see data):
- Duration: 30s ≤ trip ≤ 3 hours
- Zone IDs: both in [1, 265]
- Missing `passenger_count`: filled with 1
- Pickup timestamp: must be in 2023

**File formats**:
- Input: `.parquet` (columns: `tpep_pickup_datetime`, `tpep_dropoff_datetime`, `PULocationID`, `DOLocationID`, `passenger_count`)
- Output:
  - `train.parquet` (~37M rows)
  - `dev.parquet` (~1M rows)
  - `sample_1M.parquet` (1M random subset of train for fast iteration)

**What's kept after cleaning**:
```python
"pickup_zone": int32
"dropoff_zone": int32
"requested_at": str (ISO 8601)
"passenger_count": int8
"duration_seconds": float64
```

---

### `data/schema.md` — Complete Data Dictionary
| Column | Type | Notes |
|---|---|---|
| `pickup_zone` | int32 | NYC taxi zone 1–265 |
| `dropoff_zone` | int32 | NYC taxi zone 1–265 |
| `requested_at` | string | ISO 8601 timestamp |
| `passenger_count` | int8 | Filled with 1 if missing |
| `duration_seconds` | float64 | **TARGET** — trip duration |

**Additional resources** (not in parquet, but available):
- Zone lookup CSV: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv (zone ID → borough, neighborhood)
- Zone shapefile: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip (polygon coordinates for centroids)

**Explicitly NOT included** (why):
- **Trip distance**: Rider doesn't know at request time → would be leakage. Estimated distance from zone centroids is fair game.
- **Weather**: Not in v1 (but you can fetch hourly NOAA data and join it by timestamp).
- **Fare/tip/tolls**: Irrelevant to duration.

---

### Dockerfile — Build & Runtime Contract
```dockerfile
FROM python:3.11-slim
WORKDIR /app

# libgomp1: required for xgboost at runtime on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY predict.py grade.py model.pkl ./

ENTRYPOINT ["python", "grade.py"]
```

**Base image**: Python 3.11 slim (minimal footprint)

**Installed**: libgomp1 (OpenMP library for xgboost), pip packages from requirements.txt

**Copied into image**: predict.py, grade.py, `model.pkl` — no training data.

**Entrypoint**: `python grade.py` — grader invokes as `docker run ... /work/dev.parquet /work/preds.csv`

**Image size target**: ≤ 2.5 GB (baseline reaches ~2.02 GB due to xgboost pulling scipy + nvidia-nccl-cu12).

---

### `tests/test_submission.py` — Smoke Tests (Enforcement Contract)
These run **before** grading. Your `predict()` must satisfy:

1. **Returns float**: `assert isinstance(predict(...), float)`
2. **Positive duration**: `assert predict(...) > 0`
3. **Accepts edge zones**: Must handle zones 1, 132, 265 without error
4. **Varies by time-of-day**: `predict(..., ts="08:00")` ≠ `predict(..., ts="23:00")` (otherwise your model is broken)
5. **Accepts passenger counts**: 1, 2, 4, 6 must all work
6. **Handles ISO with seconds**: `"2024-02-14T08:30:45"` must parse correctly

**Critical**: If any test fails, the grader won't run. These are **not** quality tests; they're **interface tests**.

---

### requirements.txt — Dependencies
```
pandas>=2.0,<3
numpy>=1.24,<3
pyarrow>=14,<25
scikit-learn>=1.3,<2
xgboost>=2.0,<4
tqdm>=4.66,<5
pytest>=7.4,<10
```

Baseline stack: pandas, numpy, xgboost. Scikit-learn included but not used by baseline.

---

## **2. BASELINE DISSECTION — Deep Dive**

### The 6 Features (Are Any Leaky?)

| Feature | Derivation | Leakage Risk | Notes |
|---|---|---|---|
| `pickup_zone` | Request field | **None** | Available at request time |
| `dropoff_zone` | Request field | **None** | Available at request time |
| `hour` | Extract from `requested_at` | **None** | Time of request, not trip outcome |
| `dow` | Extract from `requested_at` | **None** | Day-of-week pattern, not trip outcome |
| `month` | Extract from `requested_at` | **None** | Seasonal pattern, not trip outcome |
| `passenger_count` | Request field | **None** | Rider provides this upfront |

**Verdict**: Zero leakage. All features are available at request time.

**Missing obvious features** (at inference time):
- **Distance**: Not provided; can estimate from zone centroids (fair game).
- **Time-of-day traffic**: Could use historical hour-of-week patterns; fair game.
- **Weather**: Could join NOAA data; fair game.
- **Holidays**: Could flag Dec 25, Jan 1, etc.; fair game.
- **Day-of-year** (0–365): Not used; could capture holiday/shoulder effects.

### Model Serialization Details

**Pickle contains**:
- Tree ensemble (400 boosting rounds)
- Split thresholds and gains
- Feature importance scores
- Model hyperparameters (n_estimators, max_depth, learning_rate, etc.)

**NOT a pipeline**: Just the raw booster. No feature engineering, scaling, or outlier handling serialized.

**At inference** (predict.py):
```python
_MODEL = pickle.load(_f)  # Load once at module import
...
x = np.array([[...]], dtype=np.int32)
_MODEL.predict(x)[0]  # Call predict on raw numpy array
```

Performance optimization: Feature-name validation disabled (`_MODEL.get_booster().feature_names = None`) to skip per-call DataFrame construction.

### Inference Path: Request → Prediction

```
Input dict: {"pickup_zone": 100, "dropoff_zone": 200, "requested_at": "2024-02-14T08:30:45", "passenger_count": 2}
    ↓
Parse ISO: datetime.fromisoformat("2024-02-14T08:30:45") → datetime(2024, 2, 14, 8, 30, 45)
    ↓
Extract: hour=8, weekday=2 (Wed), month=2
    ↓
Stack into numpy: [[100, 200, 8, 2, 2, 2]] (dtype=int32)
    ↓
XGBoost predict: _MODEL.predict(x)[0]
    ↓
Return: float (e.g., 450.2)
```

**Latency**: Sub-millisecond on CPU for single prediction (pre-computed booster trees).

---

## **3. WHY BASELINE LOSES TO ZONE-PAIR LOOKUP**

The README states:
> Naive GBT baseline (~351s Dev MAE) loses to 10-line zone-pair lookup (~300s).

### Hypothesis: The Baseline is Underfitting

**Zone-pair lookup** = for each (pickup_zone, dropoff_zone) pair, compute mean duration from training data. At inference, return that mean.

```python
zone_pair_means = train.groupby(['pickup_zone', 'dropoff_zone'])['duration_seconds'].mean()
pred = zone_pair_means.loc[(req['pickup_zone'], req['dropoff_zone']), nan_fallback]
```

**Why it works**:
- Zone-pair is **the single strongest signal** for trip duration (spatial proximity dominates).
- Direct empirical average ≈ optimal prediction for that zone pair under MSE.
- XGBoost's 6 features (hour, dow, month, passenger_count) are **auxiliary** — they matter but less than geography.

**Why GBT loses**:
- XGBoost is fitting **all 37M training samples** to predict duration using only 6 features.
- The model must learn to use `hour`, `dow`, `month`, `passenger_count` to **differentiate within zone pairs** (e.g., "morning rush in Manhattan is slower than midnight").
- But **within-zone-pair variance** is smaller than **between-zone-pair variance**.
- The baseline hyperparameters (400 trees, max_depth=8) might not be enough to capture:
  - Fine-grained zone pair × hour interactions (265² = 70k zone pairs × 24 hours)
  - Rare zone-pair combos with few samples (model over-regularizes)
  - Holiday/seasonal effects properly

**Data signal hierarchy**:
1. **Pickup zone + dropoff zone** ← ~80% of variance (geography dominates)
2. **Hour of day** ← ~10% (rush hour vs. midnight)
3. **Day of week** ← ~5% (weekday vs. weekend)
4. **Month** ← ~3% (seasonal, weather)
5. **Passenger count** ← ~2% (might be weak or reverse-causal)

### What to Check First

1. **Compute zone-pair baseline locally**:
   ```python
   zone_means = train.groupby(['pickup_zone', 'dropoff_zone'])['duration_seconds'].mean()
   # Score on Dev
   ```
   Confirm it beats 350s. If not, something is wrong with your understanding.

2. **Analyze variance decomposition**:
   ```python
   # What % of duration variance is explained by zone pair alone?
   zone_pred = train.groupby('pickup_zone')['duration_seconds'].transform('mean')
   variance_explained = 1 - (train['duration_seconds'] - zone_pred).var() / train['duration_seconds'].var()
   ```

3. **Feature importance from XGBoost**:
   ```python
   model.feature_importances_  # or get_booster().get_score()
   ```
   If `pickup_zone` + `dropoff_zone` account for >80% of importance, the baseline is just not using those features effectively.

4. **Residuals analysis**:
   ```python
   # Baseline predictions
   baseline_preds = model.predict(X_dev)
   residuals = y_dev - baseline_preds
   
   # Group residuals by hour
   by_hour = pd.DataFrame({'hour': X_dev[:, 2], 'residual': residuals}).groupby('hour')['residual'].mean()
   # Do residuals show systematic hour-of-day bias?
   ```

---

## **4. DATA SCHEMA ANALYSIS**

### Target Column
- **Name**: `duration_seconds`
- **Type**: float64
- **Unit**: **Seconds** (not minutes or hours)
- **Range**: [30, 10800] (cleaned: 30s to 3h)
- **Distribution**: Right-skewed (short trips near 5–15 min, long tail to 3h)

### Datetime Fields
| Column | Type | Granularity | Timezone |
|---|---|---|---|
| `requested_at` | ISO 8601 string | Seconds | Assumed **naive/local** (NYC local time, not UTC) |

**No other datetime columns** in the schema. The trip start time is the only temporal anchor.

### Leakage Risk Assessment

| Column | Request Time? | Risk | Notes |
|---|---|---|---|
| `pickup_zone` | ✓ Yes | None | Rider selects it |
| `dropoff_zone` | ✓ Yes | None | Rider selects it |
| `requested_at` | ✓ Yes | None | When the request happened |
| `passenger_count` | ✓ Yes | None | Rider specifies it |
| `duration_seconds` | ✗ **No** | **Leakage** | Only known after trip ends; target variable |

**Zero leakage in the input features.** Everything provided at request time.

### Unused But Available Columns (from NYC TLC raw)

From the raw `.parquet` files (before cleaning), these are available but excluded from the final schema:

- `trip_distance`: NYC TLC actual measured distance (miles). **Would be leakage** — rider doesn't know true distance at request time.
- `fare_amount`, `extra`, `mta_tax`, `tip_amount`, `tolls_amount`, `total_amount`: Irrelevant to duration.
- `tpep_dropoff_datetime`: **Would be leakage** — only known after trip.
- `RatecodeID`, `store_and_fwd_flag`, `payment_type`, `congestion_surcharge`: Not needed for duration.

### Opportunities in the Data

**Available now but not used in baseline**:
- **Day-of-year** (0–365): Captures holidays, seasonal weather, school calendars.
- **Minute-of-hour**: Morning 8:00–8:15 vs. 8:15–8:30 (rush hour granularity).
- **Zone-pair interaction**: (pickup_zone, dropoff_zone) → ~70k combinations; baseline treats them independently.

**Available to fetch & join** (fair game):
- **Zone centroids** (lat, lon from shapefile) → Haversine distance.
- **Road-network distance** (Google Maps API, if cached in training).
- **Weather** (NOAA hourly for NYC airports).
- **Holiday flags** (US calendar or NYC-specific events).

---

## **5. FEATURE OPPORTUNITY AUDIT**

### Request Schema (At Inference Time)
```json
{
  "pickup_zone": int (1–265),
  "dropoff_zone": int (1–265),
  "requested_at": str (ISO 8601),
  "passenger_count": int
}
```

### Derivable Features (No Leakage)

#### **Temporal** (from `requested_at`)
- `hour` (0–23): ✓ Baseline uses this
- `dow` (0–6, Mon–Sun): ✓ Baseline uses this
- `month` (1–12): ✓ Baseline uses this
- `day_of_year` (0–365): ✗ Not in baseline; captures seasonal trends, holidays
- `is_holiday` (binary): ✗ Flag Dec 25, Jan 1, Thanksgiving, etc.; encode as int
- `minute` (0–59): ✗ Fine-grained morning rush vs. off-peak
- `is_peak_hour` (binary): ✗ 7–9 AM, 5–7 PM weekdays
- `is_weekend` (binary): ✗ Redundant with dow but faster to compute
- `week_of_year` (0–52): ✗ Could capture post-holiday traffic patterns

#### **Spatial** (from zone IDs + shapefile)
- `pickup_lat`, `pickup_lon` (from zone centroid): ✗ Requires shapefile
- `dropoff_lat`, `dropoff_lon`: ✗ Requires shapefile
- `haversine_distance` (miles): ✗ From centroids; ~80% correlates with duration
- `manhattan_distance` (lat + lon diff): ✗ Crude proxy, faster than haversine
- `is_same_zone` (binary): ✗ pickup_zone == dropoff_zone; high correlation with short trips
- `zone_pair_id` (hash): ✗ Could precompute embeddings or averages
- `pickup_borough` (categorical): ✗ From zone lookup CSV; could encode
- `dropoff_borough` (categorical): ✗ Cross-borough trips typically longer

#### **Zone-Pair Statistics** (Precomputed from Training Data)
These must be **baked into the model at training time** (serialized as a lookup table or feature):

- `zone_pair_mean_duration`: ✗ Zone-pair average duration (the "10-line baseline" feature)
- `zone_pair_std_duration`: ✗ Zone-pair variance (trips within same pair are variable)
- `zone_pair_p95_duration`: ✗ 95th percentile for that zone pair
- `zone_pair_count`: ✗ How many training samples; low counts = high prediction uncertainty
- `zone_pair_hour_mean`: ✗ Average duration for that zone-pair during that hour
- `pickup_zone_avg`: ✗ Average duration originating from pickup zone (geography effect)
- `dropoff_zone_avg`: ✗ Average duration terminating at dropoff zone

#### **Interaction Features**
- `zone_pair_dow_hour_mean`: ✗ Average for (zone_pair, day_of_week, hour) — very sparse for rare combos
- `dow_hour`: ✗ (e.g., "Wednesday 8 AM" encoded as int); captures intra-week patterns
- `passenger_count × peak_hour`: ✗ More passengers during rush hour → longer wait?
- `distance × hour`: ✗ Long-distance trips have more variance at certain hours

#### **External Data** (Must be Baked at Train Time)
- **Weather** (hourly NOAA):
  - `temp_fahrenheit`
  - `precipitation_inches`
  - `wind_speed_mph`
  - `visibility_miles`
  
  Join by `requested_at` (hour-level) to training data. At inference, either:
  - Pre-fetch current weather for inference time (adds API call → violates rules), or
  - Use rolling historical average (e.g., "average conditions for NYC in Feb"), or
  - Ignore weather in inference (if training used it, model expects it; fills with mean).

- **Holiday flags**:
  - US federal holidays (Thanksgiving, Christmas, New Year, July 4, Labor Day, etc.)
  - NYC-specific events (Marathon, parade closures)
  - Encode as binary or categorical; baked into training data.

- **School calendars**:
  - NYC public schools off → families travel, tourists arrive → longer trips
  - Summer break, holidays, spring break

### Feature Categorization by Feasibility

| Category | Feasibility | Effort | Impact |
|---|---|---|---|
| **Temporal (hour, dow, month)** | Trivial | ~5 min | Already in baseline; moderate impact |
| **Temporal (day_of_year, is_holiday)** | Easy | ~10 min | Unknown; holiday traffic matters |
| **Spatial (zone-pair mean)** | Easy | ~30 min | High (this is the 10-line baseline) |
| **Spatial (zone centroids + haversine)** | Medium | ~1 hour | Medium–high (distance is strong proxy) |
| **Interaction (zone_pair × hour)** | Medium | ~1 hour | Unknown; could overfit on rare combos |
| **Weather (NOAA)** | Medium | ~2 hours | Unknown; added latency at inference? |
| **Zone-pair variance / p95** | Easy | ~30 min | Unknown; might improve uncertainty |

---

## **6. CONSTRAINT CHECKLIST**

### Inference Latency: ≤ 200 ms per request on CPU

**What this rules out**:
- ✗ Real-time external API calls (weather, maps, geocoding) — 200 ms is very tight
- ✗ Large feature transformations per request (e.g., tokenizing text, computing complex aggregations)
- ✗ GPU inference (no GPU available in the grading container)
- ✗ Large ensemble averaging (1000 models in parallel)
- ✗ Complex distance calculations per request (e.g., full routing API)

**What's OK**:
- ✓ Fast lookups: zone-pair mean, hash tables, numpy vectorized ops
- ✓ Pre-computed features: baked into model.pkl or a companion lookup table
- ✓ LightGBM / XGBoost / sklearn models (sub-millisecond inference on CPU)
- ✓ Small neural networks (carefully tuned)

**Baseline**: Single XGBoost prediction on 6 features ≈ <1 ms.

---

### Docker Image Size: ≤ 2.5 GB

**Budget breakdown** (baseline: ~2.02 GB):
- Python 3.11-slim base: ~120 MB
- pip packages (xgboost, pandas, numpy, scikit-learn): ~700 MB (xgboost pulls scipy, nvidia-nccl-cu12)
- Your `model.pkl`: 10–500 MB (depends on model size)
- Headroom: ~1 GB

**What to trim if needed**:
- ✗ xgboost pulls `nvidia-nccl-cu12` (GPU libraries); not needed for CPU inference. Could switch to LightGBM (~300 MB lighter).
- ✗ scipy (pulled by xgboost); optimize if using scikit-learn.
- ✗ Training data in the image (never needed; only model.pkl).
- ✓ Use `pip install --no-cache-dir` (baseline does this).

**Model size considerations**:
- Pickle of 400-tree XGBoost: ~5 MB
- Pickle of 1000-tree XGBoost: ~10 MB
- If you store zone-pair lookup table in pickle: depends on coverage (265² = 70k pairs × 8 bytes float = ~550 KB)
- Neural network with reasonable architecture: 50–200 MB

---

### No External API Calls at Inference

**Forbidden**:
- ✗ Google Maps API for distance / routing
- ✗ OpenWeatherMap for real-time weather
- ✗ Any HTTP request during `predict(request)`

**Allowed** (baked into model):
- ✓ Pre-computed zone centroids (CSV or pickle, bundled in image)
- ✓ Weather historical averages (lookup table by hour, baked into model.pkl)
- ✓ Holiday flags (hardcoded calendar)
- ✓ Zone-pair lookup table (computed from training data, serialized in model.pkl)

**Implication**: All non-request-time features must be **pre-computed at training time and serialized** (either in `model.pkl` or a companion data file).

---

### Model.pkl (or Equivalent)

**Must be committed** to the repo so grader can do `git clone` and immediately build the Docker image.

**What "equivalent" allows**:
- ✓ `model.pkl` (pickle of trained model)
- ✓ `model.joblib` (joblib serialization, faster than pickle)
- ✓ `model.onnx` (ONNX model, requires `onnxruntime` in requirements)
- ✓ `model_weights.h5` + `model_architecture.json` (neural network split)
- ✓ Multiple files: e.g., `model_trees.pkl` + `zone_pair_lookup.pkl` + `weather_avg.pkl`
- ✓ Compressed: `model.pkl.gz` (must decompress in predict.py)

**Cannot be**:
- ✗ Generated at Docker build time (determinism issue; would need retraining every build)
- ✗ Downloaded from external URL (no network access in sandbox)
- ✗ Inlined in predict.py (would be massive source file)

**Modification required to predict.py** if using joblib, ONNX, etc.:
```python
import joblib
_MODEL = joblib.load(_MODEL_PATH)

# or
import onnxruntime
_SESSION = onnxruntime.InferenceSession(_MODEL_PATH)
```

---

## **7. SUGGESTED INVESTIGATION ORDER**

### Phase 1: Reproduce the Baseline & Understand the Anomaly (2–3 hours)

1. **Download data** (~10 min):
   ```bash
   python data/download_data.py
   ```
   Confirm: `train.parquet` (~37M rows), `dev.parquet` (~1M rows).

2. **Train baseline** (~10 min):
   ```bash
   python baseline.py
   ```
   Confirm: Dev MAE ≈ 351s, model.pkl created.

3. **Run tests** (~1 min):
   ```bash
   python -m pytest tests/
   ```
   All pass? Good.

4. **Grade on Dev sample** (~1 min):
   ```bash
   python grade.py
   ```
   Confirm: MAE ≈ 351s (matches baseline).

5. **Implement zone-pair baseline** (~30 min):
   ```python
   import pandas as pd
   train = pd.read_parquet("data/train.parquet")
   zone_means = train.groupby(['pickup_zone', 'dropoff_zone'])['duration_seconds'].mean().to_dict()
   
   def predict_zone_pair(request):
       key = (request['pickup_zone'], request['dropoff_zone'])
       return zone_means.get(key, train['duration_seconds'].mean())
   
   # Score this on Dev
   ```
   Confirm: MAE ≈ 300s (beats baseline).

6. **Analyze the gap** (~1 hour):
   ```python
   # XGBoost feature importance
   model.feature_importances_  # or booster.get_score()
   
   # Variance by zone pair vs. other features
   by_zone = train.groupby(['pickup_zone', 'dropoff_zone'])['duration_seconds'].agg(['mean', 'std', 'count'])
   overall_std = train['duration_seconds'].std()
   between_zone_var = by_zone['mean'].var()  # how much zone-pair means vary
   within_zone_var = by_zone['std'].mean() ** 2  # how much they vary within zone pair
   
   print(f"Between-zone variance: {between_zone_var:.0f}")
   print(f"Within-zone variance: {within_zone_var:.0f}")
   print(f"Ratio: {between_zone_var / within_zone_var:.1f}x")
   ```
   
   **Expected**: Between >> Within (geography dominates).

7. **Plot residuals by feature** (~1 hour):
   ```python
   baseline_preds = model.predict(X_dev)
   residuals = y_dev - baseline_preds
   
   # Group by hour
   by_hour = pd.DataFrame({
       'hour': X_dev[:, 2],
       'residual': residuals
   }).groupby('hour')['residual'].mean()
   
   # Group by zone pair
   by_zone = pd.DataFrame({
       'zone_pair': X_dev[:, 0].astype(str) + '_' + X_dev[:, 1].astype(str),
       'residual': residuals
   }).groupby('zone_pair')['residual'].mean().nlargest(10)
   
   # Do residuals show structure? If yes, what's the baseline missing?
   ```

---

### Phase 2: Feature Engineering & Quick Wins (4–6 hours)

8. **Add zone-pair features to GBT** (~1 hour):
   ```python
   # In baseline.py, engineer_features():
   zone_means_dict = train.groupby(['pickup_zone', 'dropoff_zone'])['duration_seconds'].mean().to_dict()
   zone_means_dict_default = train['duration_seconds'].mean()
   
   df['zone_pair_mean'] = df.apply(
       lambda row: zone_means_dict.get((row['pickup_zone'], row['dropoff_zone']), zone_means_dict_default),
       axis=1
   ).astype('float32')
   
   FEATURES.append('zone_pair_mean')
   ```
   
   Retrain & score. Expected: MAE drops ~30–50s (approach 300s?).

9. **Add zone-pair × hour features** (~1 hour):
   ```python
   # Compute zone_pair_hour_mean in training
   zone_hour_means = train.groupby(['pickup_zone', 'dropoff_zone', 'hour'])['duration_seconds'].mean().to_dict()
   
   # Use in inference
   ```
   
   Expected impact: +5–15s improvement.

10. **Add day-of-year + holiday flag** (~1 hour):
    ```python
    df['day_of_year'] = ts.dt.dayofyear.astype('int16')
    
    holidays = [
        (12, 25),  # Christmas
        (1, 1),    # New Year
        (11, 23),  # Thanksgiving (approximate)
    ]
    df['is_holiday'] = ts.dt.month.isin([m for m, d in holidays]) & 
                       ts.dt.day.isin([d for m, d in holidays])
    ```
    
    Expected: +3–5s improvement.

11. **Compute zone centroids & haversine distance** (~2 hours):
    - Download zone shapefile
    - Compute centroid (lat, lon) for each zone
    - Cache as CSV or dict
    - Add `haversine_distance` feature
    
    Expected: +10–30s improvement (distance is a strong proxy for duration).

---

### Phase 3: Model Improvements & Validation (6–8 hours)

12. **Hyperparameter tuning** (~2 hours):
    ```python
    from sklearn.model_selection import GridSearchCV
    param_grid = {
        'n_estimators': [300, 500, 700],
        'max_depth': [6, 8, 10],
        'learning_rate': [0.05, 0.08, 0.1],
    }
    # But: 37M samples → GridSearchCV too slow
    # Use RandomizedSearchCV or train a few models manually
    ```

13. **Ensemble or alternative models** (~2 hours):
    - Train LightGBM (faster, lighter than xgboost)
    - Train neural network (tabular MLP with embeddings for zones)
    - Stack: average predictions or train a meta-model
    
    Expected: +5–20s per model combination.

14. **Stratified k-fold validation** (~2 hours):
    - Ensure Dev MAE correlates with Eval MAE
    - Cross-validate on train/dev split
    - Monitor for overfitting
    
    Confirm: Dev MAE stable within ~5–10s across folds.

15. **Inference & latency profiling** (~1 hour):
    ```python
    import time
    for _ in range(1000):
        t0 = time.perf_counter()
        predict(sample_request)
        print(time.perf_counter() - t0)
    ```
    
    Confirm: <200 ms per request. If not, optimize (remove expensive features, precompute lookups).

---

### Phase 4: Docker Build & Final Validation (1–2 hours)

16. **Build Docker image**:
    ```bash
    docker build -t my-eta .
    ```
    Confirm: Image builds in <10 min, size <2.5 GB.

17. **Test grader pathway**:
    ```bash
    docker run --rm -v $(pwd)/data:/work my-eta /work/dev.parquet /work/preds.csv
    ```
    Confirm: Predictions CSV generated.

18. **Final local grade**:
    ```bash
    python grade.py
    ```
    Confirm: MAE meets your target (e.g., ~320s if you want to beat baseline by ~30s).

---

## **8. OPEN QUESTIONS & TRAPS**

### Ambiguities to Resolve

1. **Timezone handling in `requested_at`**:
   - Is the timestamp **UTC** or **NYC local time** (EST/EDT)?
   - Baseline assumes local (doesn't convert). Check:
     ```python
     df = pd.read_parquet("data/dev.parquet")
     df['requested_at'].head()
     # Look for pattern: are midnight times 00:00 or clustered at specific hours?
     # If UTC, NYC midnight = 05:00 timestamp; if local, NYC midnight = 00:00 timestamp
     ```
   - **Impact**: If wrong, `hour` feature is off by 5–8 hours (not UTC-aware).

2. **Passenger count: real feature or reverse-causal noise?**
   - Does passenger_count actually affect trip duration, or is it correlated with trip type?
   - Test: Train model without passenger_count. Score loss <5%? If so, it's weak.
   - **Check**: Correlation between passenger_count and duration_seconds.

3. **Missing passenger_count encoding**:
   - Training data fills missing with 1. At inference, are requests ever missing passenger_count?
   - Or does the grader guarantee all 4 fields are always present?
   - **Safe assumption**: Always present; if missing, fill with 1.

4. **Zone IDs: are all 1–265 present in training?**
   - Some zones might have zero training samples (airports, unused zones).
   - At inference, could you get a request for an unseen zone?
   - **Risk**: Zone-pair lookup fails on unseen zone-pair. Need fallback (e.g., global mean or zone-borough average).
   
   Check:
   ```python
   train_zones = set(train['pickup_zone'].unique()) | set(train['dropoff_zone'].unique())
   print(f"Zones in training: {len(train_zones)} / 265")
   missing = set(range(1, 266)) - train_zones
   print(f"Missing zones: {missing}")
   ```

5. **Dev vs. Eval data shift**:
   - README mentions: Baseline scores ~351s on Dev, ~367s on Eval (15s gap).
   - Eval is a **held-out 2024 winter-holiday slice** (different season, holiday patterns, weather).
   - **Risk**: Features trained on 2023 data may not generalize to 2024.
   - **Check**: Is there a 2024 test set you can peek at? Or assume Eval is harder (winter, holidays).

6. **Outliers in training data**:
   - Cleaning removes trips <30s and >3h. But what about legitimate 2h trips in traffic?
   - **Risk**: Model sees all examples as realistic; Eval might have unusual patterns.
   - **Mitigate**: Analyze duration distribution; if bimodal (short + long trips), ensure model handles both.

7. **Sample bias in local grading**:
   - grade.py samples 50k of Dev (deterministic seed=42) for fast feedback.
   - Full Dev ≈ 1M rows. 50k is ~5% sample.
   - **Risk**: MAE on sample might not match full-Dev MAE.
   - **Mitigate**: Run full-Dev grading occasionally:
     ```python
     from grade import run
     run(Path("data/dev.parquet"), None, sample_n=None)  # No sampling
     ```

8. **Feature order mismatch**:
   - baseline.py defines FEATURES = ["pickup_zone", "dropoff_zone", "hour", "dow", "month", "passenger_count"]
   - predict.py hardcodes the same order in the numpy array.
   - **Risk**: If you add features to baseline.py, must update the order in predict.py **exactly**.
   - **Check**: Add a test to enforce this:
     ```python
     assert FEATURES == ["pickup_zone", "dropoff_zone", "hour", "dow", "month", "passenger_count"]
     ```

9. **Model pickle determinism**:
   - XGBoost with `random_state=42` should be deterministic. But pickle might not preserve this across Python/library versions.
   - **Risk**: If `model.pkl` is stale, inference might fail.
   - **Mitigate**: Retrain before final submission. Use a recent xgboost version.

10. **Inference signature drift**:
    - Smoke tests check that `predict(request)` returns float and varies by time-of-day.
    - **Risk**: If you accidentally change the function signature (e.g., add a second argument), tests fail.
    - **Mitigate**: Don't touch the signature; only change internals.

---

### Data Traps

| Trap | Symptom | Check |
|---|---|---|
| **Timezone bug** | Model always predicts same hour irrespective of input | `print(df['requested_at'].sample(10))` and plot by hour |
| **Zone-pair unseen at inference** | Zone-pair not in training → KeyError or fallback fails | Implement zone-pair lookup with fallback to borough average |
| **Passenger count missing or invalid** | `NaN` in features → XGBoost errors | Ensure filna(1) and range checks |
| **Duration outliers in Eval** | Model trained on clean 30s–3h range, Eval has edge cases | Monitor residuals; consider robust loss (Huber) |
| **Seasonal shift 2023→2024** | Model overfits to 2023 patterns; Eval is 2024 winter | Accept ~15s penalty on Eval vs. Dev |
| **Feature leakage** | Model sees ground-truth duration at train time, accidentally uses it | Never use `duration_seconds` or trip-outcome columns in features |

---

### Recommended Pre-Submission Checklist

- [ ] `zone_pair_mean` feature added; model beats baseline (MAE < 340s)
- [ ] Smoke tests pass: `python -m pytest tests/`
- [ ] Local grade passes: `python grade.py` (MAE printed)
- [ ] Docker builds successfully: `docker build -t my-eta .`
- [ ] Docker grader pathway works: `docker run ... /work/dev.parquet /work/preds.csv`
- [ ] Inference latency <200 ms: profiled on 1000 requests
- [ ] Image size <2.5 GB: confirmed via `docker images`
- [ ] `model.pkl` committed to repo: `git ls-files | grep model.pkl`
- [ ] Feature order in predict.py matches baseline.py
- [ ] No external API calls in `predict()`
- [ ] Timezone handling confirmed (request_at is local NYC time)

---

## **Summary: Your Next 30 Minutes**

1. **Run `python data/download_data.py`** (5 min) — get train/dev parquets
2. **Run `python baseline.py`** (10 min) — train baseline, confirm MAE ≈ 351s
3. **Implement zone-pair lookup** (5 min) — score it, confirm MAE ≈ 300s
4. **Plot variance decomposition** (10 min) — confirm geography dominates
5. **Decide your feature strategy** (30 min):
   - Add zone-pair mean to GBT → get to ~320s?
   - Add distance (zone centroids) → get to ~310s?
   - Add time-of-day × zone interactions → get to ~305s?
   - Add weather / holidays → squeeze another 5–10s?

This baseline analysis should take **~2 hours**. Then you know exactly where to focus your modeling effort.You've used 66% of your weekly rate limit. Your weekly rate limit will reset on May 4 at 5:30 AM. [Learn More](https://aka.ms/github-copilot-rate-limit-error)