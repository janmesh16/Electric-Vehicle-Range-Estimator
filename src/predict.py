"""Model loading and prediction utilities for Case Study 115.

Provides Streamlit-independent helpers to load the persisted Scikit-Learn
Pipeline (StandardScaler + MLPRegressor), validate and format input records,
compute single-point driving range predictions, and generate What-If speed
curves across 20-100 km/h.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, FEATURE_SPECS, MODEL_PIPELINE_PATH

NumericInput = Union[int, float]
AcInput = Union[bool, int]


def load_model(model_path: Path = MODEL_PIPELINE_PATH) -> Pipeline:
    """Load the pre-trained StandardScaler + MLPRegressor pipeline from disk.

    Raises:
        FileNotFoundError: If the trained pipeline file does not exist.
        RuntimeError: If deserialization fails or the loaded object cannot predict.
    """
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Trained model pipeline not found at '{resolved_path}'. "
            "Please run '.venv/bin/python -m src.train' first to generate it."
        )

    try:
        pipeline = joblib.load(resolved_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load trained model pipeline from '{resolved_path}': {exc}"
        ) from exc

    if not hasattr(pipeline, "predict"):
        raise RuntimeError(
            f"Loaded artifact at '{resolved_path}' is invalid and has no predict() method."
        )

    return pipeline


def _validate_numeric_feature(name: str, value: NumericInput) -> float:
    """Validate a continuous numeric input against configured feature bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"Feature '{name}' must be a numeric value, got {type(value).__name__}.")

    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"Feature '{name}' must be finite, got {value}.")

    spec = FEATURE_SPECS[name]
    if numeric_value < spec.min_value or numeric_value > spec.max_value:
        raise ValueError(
            f"Feature '{name}' ({numeric_value} {spec.unit}) is outside supported "
            f"range [{spec.min_value}, {spec.max_value}] {spec.unit}."
        )
    return numeric_value


def _normalize_ac_usage(ac_usage: AcInput) -> int:
    """Convert AC usage boolean or integer flag strictly into 0 (OFF) or 1 (ON)."""
    if isinstance(ac_usage, bool):
        return int(ac_usage)
    if isinstance(ac_usage, (int, np.integer)) and int(ac_usage) in (0, 1):
        return int(ac_usage)
    raise ValueError(
        f"Feature 'ac_usage' must be boolean or integer 0/1, got {ac_usage!r}."
    )


def prepare_input_dataframe(
    battery_capacity_kwh: NumericInput,
    avg_speed_kmh: NumericInput,
    vehicle_load_kg: NumericInput,
    outside_temp_c: NumericInput,
    ac_usage: AcInput,
) -> pd.DataFrame:
    """Validate all five inputs and build a DataFrame in exact training column order."""
    validated = {
        "battery_capacity_kwh": _validate_numeric_feature(
            "battery_capacity_kwh", battery_capacity_kwh
        ),
        "avg_speed_kmh": _validate_numeric_feature("avg_speed_kmh", avg_speed_kmh),
        "vehicle_load_kg": _validate_numeric_feature("vehicle_load_kg", vehicle_load_kg),
        "outside_temp_c": _validate_numeric_feature("outside_temp_c", outside_temp_c),
        "ac_usage": _normalize_ac_usage(ac_usage),
    }

    df = pd.DataFrame([validated], columns=FEATURE_COLUMNS)
    for col in FEATURE_COLUMNS[:-1]:
        df[col] = df[col].astype("float64")
    df["ac_usage"] = df["ac_usage"].astype("int64")
    return df


def _validate_predictions(predictions: np.ndarray) -> np.ndarray:
    """Ensure model predictions are finite and strictly positive kilometres."""
    preds = np.asarray(predictions, dtype="float64")
    if preds.size == 0 or not np.all(np.isfinite(preds)):
        raise RuntimeError("Model returned non-finite prediction values.")
    if np.any(preds <= 0.0):
        raise RuntimeError(
            f"Model returned non-positive range prediction (min={float(np.min(preds)):.2f} km)."
        )
    return preds


def predict_range(
    pipeline: Pipeline,
    battery_capacity_kwh: NumericInput,
    avg_speed_kmh: NumericInput,
    vehicle_load_kg: NumericInput,
    outside_temp_c: NumericInput,
    ac_usage: AcInput,
) -> float:
    """Predict EV driving range in kilometres for a single set of conditions."""
    if pipeline is None or not hasattr(pipeline, "predict"):
        raise ValueError("A valid fitted prediction pipeline must be provided.")

    input_df = prepare_input_dataframe(
        battery_capacity_kwh=battery_capacity_kwh,
        avg_speed_kmh=avg_speed_kmh,
        vehicle_load_kg=vehicle_load_kg,
        outside_temp_c=outside_temp_c,
        ac_usage=ac_usage,
    )
    preds = _validate_predictions(pipeline.predict(input_df))
    return float(preds[0])


def predict_range_curve(
    pipeline: Pipeline,
    battery_capacity_kwh: NumericInput,
    vehicle_load_kg: NumericInput,
    outside_temp_c: NumericInput,
    ac_usage: AcInput,
    min_speed: int = 20,
    max_speed: int = 100,
    step: int = 1,
) -> pd.DataFrame:
    """Predict EV range across a speed sweep while fixing all other features.

    Defaults sweep 20 to 100 km/h at 1 km/h increments (81 points) using the
    saved MLPRegressor pipeline.
    """
    if pipeline is None or not hasattr(pipeline, "predict"):
        raise ValueError("A valid fitted prediction pipeline must be provided.")

    if step <= 0:
        raise ValueError(f"Speed step must be positive, got {step}.")

    speed_spec = FEATURE_SPECS["avg_speed_kmh"]
    if min_speed < speed_spec.ui_min_value or max_speed > speed_spec.ui_max_value or min_speed > max_speed:
        raise ValueError(
            f"Speed sweep bounds [{min_speed}, {max_speed}] must lie within "
            f"[{speed_spec.ui_min_value}, {speed_spec.ui_max_value}] km/h."
        )

    battery_val = _validate_numeric_feature("battery_capacity_kwh", battery_capacity_kwh)
    load_val = _validate_numeric_feature("vehicle_load_kg", vehicle_load_kg)
    temp_val = _validate_numeric_feature("outside_temp_c", outside_temp_c)
    ac_val = _normalize_ac_usage(ac_usage)

    speeds = np.arange(min_speed, max_speed + 1, step, dtype="float64")
    curve_input_df = pd.DataFrame(
        {
            "battery_capacity_kwh": np.full(speeds.shape, battery_val, dtype="float64"),
            "avg_speed_kmh": speeds,
            "vehicle_load_kg": np.full(speeds.shape, load_val, dtype="float64"),
            "outside_temp_c": np.full(speeds.shape, temp_val, dtype="float64"),
            "ac_usage": np.full(speeds.shape, ac_val, dtype="int64"),
        },
        columns=FEATURE_COLUMNS,
    )

    predicted_ranges = _validate_predictions(pipeline.predict(curve_input_df))

    return pd.DataFrame(
        {
            "avg_speed_kmh": speeds.astype("int64"),
            "predicted_range_km": np.round(predicted_ranges, 2),
        }
    )
