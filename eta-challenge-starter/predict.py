"""Submission interface — this is what Gobblecube's grader imports.

The grader will call `predict` once per held-out request. The signature below
is fixed; everything else (model type, preprocessing, etc.) is yours to change.
"""

from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

_MODEL_PATH = Path(__file__).parent / "model.pkl"
_MODEL_PATH = Path(__file__).parent / "model.pkl"

with open(_MODEL_PATH, "rb") as _f:
    _ARTIFACT = pickle.load(_f)

# Backwards-compatible: artifact may be the raw model (old style) or dict (new)
if isinstance(_ARTIFACT, dict):
    _MODEL = _ARTIFACT["model"]
    _ZONE_PAIR_MEANS = _ARTIFACT.get("zone_pair_means", {})
    _GLOBAL_MEAN = _ARTIFACT.get("global_mean", None)
    _FEATURE_ORDER = _ARTIFACT.get("feature_order", None)
else:
    _MODEL = _ARTIFACT
    _ZONE_PAIR_MEANS = {}
    _GLOBAL_MEAN = None
    _FEATURE_ORDER = None

# Disable xgboost's feature-name validation when possible
if hasattr(_MODEL, "get_booster"):
    try:
        _MODEL.get_booster().feature_names = None
    except Exception:
        pass


def predict(request: dict) -> float:
    """Predict trip duration in seconds.

    Input schema:
        {
            "pickup_zone":     int,   # NYC taxi zone, 1-265
            "dropoff_zone":    int,
            "requested_at":    str,   # ISO 8601 datetime
            "passenger_count": int,
        }
    """
    ts = datetime.fromisoformat(request["requested_at"])
    pu = int(request["pickup_zone"])
    do = int(request["dropoff_zone"])
    passenger = int(request["passenger_count"])
    pair_mean = None
    if (pu, do) in _ZONE_PAIR_MEANS:
        pair_mean = _ZONE_PAIR_MEANS[(pu, do)]
    elif _GLOBAL_MEAN is not None:
        pair_mean = _GLOBAL_MEAN
    else:
        pair_mean = 0.0

    x = np.array(
        [[
            pu,
            do,
            ts.hour,
            ts.weekday(),
            ts.month,
            passenger,
            float(pair_mean),
        ]],
        dtype=np.float32,
    )
    return float(_MODEL.predict(x)[0])
