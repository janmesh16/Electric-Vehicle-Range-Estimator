"""Test A: Dataset validation checks against existing data/ev_trips_synthetic.csv."""

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_AC_VALUES,
    DATASET_COLUMNS,
    DATASET_PATH,
    DATASET_SIZE,
    FEATURE_SPECS,
    TARGET_COLUMN,
)


def test_dataset_exists_and_shape() -> None:
    """Dataset CSV must exist and contain exactly 700 rows and 6 required columns."""
    assert DATASET_PATH.exists(), f"Missing dataset at {DATASET_PATH}"
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == DATASET_SIZE
    assert list(df.columns) == DATASET_COLUMNS


def test_dataset_integrity_no_missing_duplicates_or_infinities() -> None:
    """Dataset must contain no missing values, duplicate rows, or infinite entries."""
    df = pd.read_csv(DATASET_PATH)
    assert int(df.isna().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0
    numeric_values = df.select_dtypes(include=[np.number]).to_numpy()
    assert int(np.isinf(numeric_values).sum()) == 0


def test_dataset_domains_and_positive_range() -> None:
    """All input features must stay within simulation limits and range_km > 0."""
    df = pd.read_csv(DATASET_PATH)

    for col in ("battery_capacity_kwh", "avg_speed_kmh", "vehicle_load_kg", "outside_temp_c"):
        spec = FEATURE_SPECS[col]
        assert (df[col] >= spec.min_value).all(), f"{col} below {spec.min_value}"
        assert (df[col] <= spec.max_value).all(), f"{col} above {spec.max_value}"

    ac_unique = set(df["ac_usage"].unique().tolist())
    assert ac_unique == set(ALLOWED_AC_VALUES)
    assert (df[TARGET_COLUMN] > 0.0).all()
