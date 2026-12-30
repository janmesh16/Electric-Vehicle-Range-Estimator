"""Test C & Test D: Single prediction and What-If speed curve verification."""

import math
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS
from src.predict import load_model, predict_range, predict_range_curve


@pytest.fixture(scope="module")
def trained_pipeline():
    """Load the saved pipeline once for prediction tests."""
    return load_model()


def test_single_prediction_valid_inputs(trained_pipeline) -> None:
    """predict_range() should return a finite, positive float in kilometres."""
    pred_off = predict_range(
        pipeline=trained_pipeline,
        battery_capacity_kwh=75.0,
        avg_speed_kmh=60.0,
        vehicle_load_kg=150.0,
        outside_temp_c=22.0,
        ac_usage=0,
    )
    pred_on = predict_range(
        pipeline=trained_pipeline,
        battery_capacity_kwh=75.0,
        avg_speed_kmh=60.0,
        vehicle_load_kg=150.0,
        outside_temp_c=22.0,
        ac_usage=True,
    )

    assert isinstance(pred_off, float)
    assert math.isfinite(pred_off) and pred_off > 0.0
    assert isinstance(pred_on, float)
    assert math.isfinite(pred_on) and pred_on > 0.0
    assert pred_on < pred_off


@pytest.mark.parametrize(
    "kwargs",
    [
        {"battery_capacity_kwh": -10.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 10.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 150.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": -25.0, "outside_temp_c": 22.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": -20.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": 60.0, "ac_usage": 0},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": 2},
        {"battery_capacity_kwh": 75.0, "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": -1},
        {"battery_capacity_kwh": float("nan"), "avg_speed_kmh": 60.0, "vehicle_load_kg": 150.0, "outside_temp_c": 22.0, "ac_usage": 0},
    ],
)
def test_single_prediction_invalid_inputs_raise_value_error(trained_pipeline, kwargs) -> None:
    """Invalid out-of-bounds, negative, NaN, or invalid AC inputs must raise ValueError."""
    with pytest.raises(ValueError):
        predict_range(pipeline=trained_pipeline, **kwargs)


def test_what_if_speed_curve_structure_and_consistency(trained_pipeline) -> None:
    """predict_range_curve() must sweep 20..100 km/h (81 rows), hold other inputs fixed, and match predict_range()."""
    captured_inputs: List[pd.DataFrame] = []

    class PipelineSpy:
        def __init__(self, inner):
            self._inner = inner

        def predict(self, df: pd.DataFrame) -> np.ndarray:
            captured_inputs.append(df.copy())
            return self._inner.predict(df)

    spy = PipelineSpy(trained_pipeline)
    curve_df = predict_range_curve(
        pipeline=spy,
        battery_capacity_kwh=75.0,
        vehicle_load_kg=150.0,
        outside_temp_c=22.0,
        ac_usage=0,
    )

    assert len(curve_df) == 81
    assert list(curve_df.columns) == ["avg_speed_kmh", "predicted_range_km"]
    assert int(curve_df["avg_speed_kmh"].min()) == 20
    assert int(curve_df["avg_speed_kmh"].max()) == 100
    assert np.all(np.diff(curve_df["avg_speed_kmh"].to_numpy()) == 1)
    assert np.all(np.isfinite(curve_df["predicted_range_km"].to_numpy()))
    assert (curve_df["predicted_range_km"] > 0.0).all()

    # Verify non-speed features remained strictly fixed across all 81 rows passed to pipeline.predict()
    assert len(captured_inputs) == 1
    passed_df = captured_inputs[0]
    assert list(passed_df.columns) == FEATURE_COLUMNS
    assert (passed_df["battery_capacity_kwh"] == 75.0).all()
    assert (passed_df["vehicle_load_kg"] == 150.0).all()
    assert (passed_df["outside_temp_c"] == 22.0).all()
    assert (passed_df["ac_usage"] == 0).all()

    # Curve value at 60 km/h must match single predict_range() at 60 km/h
    single_60 = predict_range(
        pipeline=trained_pipeline,
        battery_capacity_kwh=75.0,
        avg_speed_kmh=60.0,
        vehicle_load_kg=150.0,
        outside_temp_c=22.0,
        ac_usage=0,
    )
    curve_60 = float(curve_df.loc[curve_df["avg_speed_kmh"] == 60, "predicted_range_km"].iloc[0])
    assert abs(curve_60 - single_60) < 0.01
