"""Synthetic EV trip dataset generator and validator for Case Study 115.

Generates a reproducible synthetic dataset of 700 electric vehicle trips using a
documented, physics-inspired energy-consumption model.

NOTE: All generated records are synthetic educational approximations designed for
modeling non-linear EV range behavior—not real-world OEM or telematics data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.config import (
    ALLOWED_AC_VALUES,
    DATASET_COLUMNS,
    DATASET_PATH,
    DATASET_SIZE,
    FEATURE_SPECS,
    RANDOM_SEED,
    SIMULATION_PARAMS,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class ValidationCheck:
    """Result of a single dataset validation rule."""

    name: str
    passed: bool
    detail: str


def compute_energy_consumption_kwh_per_km(
    avg_speed_kmh: np.ndarray,
    vehicle_load_kg: np.ndarray,
    outside_temp_c: np.ndarray,
    ac_usage: np.ndarray,
) -> np.ndarray:
    """Compute estimated EV energy consumption (kWh/km) from trip conditions.

    Physics-inspired model components:
    1. Drivetrain base + rolling resistance scaling linearly with payload mass.
    2. Quadratic aerodynamic drag proportional to speed^2.
    3. Baseline non-HVAC auxiliary electronics power draw divided by speed (P/v).
    4. Asymmetric ambient temperature multiplier centered at 22 °C (cold penalizes
       electrochemical efficiency more strongly than moderate heat).
    5. Continuous cabin AC/HVAC power draw when ac_usage == 1, divided by speed.
    """
    p = SIMULATION_PARAMS

    # 1. Base drivetrain + payload rolling resistance (kWh/km)
    rolling_and_base = (
        p["base_consumption_kwh_per_km"]
        + p["load_penalty_kwh_per_km_per_kg"] * vehicle_load_kg
    )

    # 2. Aerodynamic drag increases quadratically with speed (kWh/km)
    aero_drag = p["aero_drag_coeff"] * (avg_speed_kmh ** 2)

    # 3. Baseline auxiliary load (electronics, pumps) over trip duration (kWh/km)
    base_aux = p["aux_base_power_kw"] / avg_speed_kmh

    # 4. Ambient temperature efficiency penalty relative to optimal 22 °C
    opt_temp = p["optimal_temp_c"]
    cold_delta = np.maximum(0.0, opt_temp - outside_temp_c)
    hot_delta = np.maximum(0.0, outside_temp_c - opt_temp)
    temp_multiplier = (
        1.0
        + p["cold_temp_penalty_per_c"] * cold_delta
        + p["hot_temp_penalty_per_c"] * hot_delta
    )

    propulsion_kwh_per_km = (rolling_and_base + aero_drag) * temp_multiplier + base_aux

    # 5. Cabin air-conditioning auxiliary power draw (kW -> kWh/km)
    ac_power_kw = ac_usage * (
        p["ac_base_power_kw"]
        + p["ac_hot_extra_kw_per_c"] * hot_delta
        + p["ac_cold_extra_kw_per_c"] * np.maximum(0.0, p["ac_cold_threshold_c"] - outside_temp_c)
    )
    ac_kwh_per_km = ac_power_kw / avg_speed_kmh

    return propulsion_kwh_per_km + ac_kwh_per_km


def generate_synthetic_trips(
    n_samples: int = DATASET_SIZE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a deterministic synthetic EV trip DataFrame."""
    rng = np.random.default_rng(seed)
    p = SIMULATION_PARAMS

    batt_spec = FEATURE_SPECS["battery_capacity_kwh"]
    speed_spec = FEATURE_SPECS["avg_speed_kmh"]
    load_spec = FEATURE_SPECS["vehicle_load_kg"]
    temp_spec = FEATURE_SPECS["outside_temp_c"]

    # Round sampled features before computing target so CSV features align cleanly
    # with the physical consumption calculation.
    battery_capacity_kwh = np.round(
        rng.uniform(batt_spec.min_value, batt_spec.max_value, size=n_samples), 1
    )
    avg_speed_kmh = np.round(
        rng.uniform(speed_spec.min_value, speed_spec.max_value, size=n_samples), 1
    )
    vehicle_load_kg = np.round(
        rng.uniform(load_spec.min_value, load_spec.max_value, size=n_samples), 1
    )
    outside_temp_c = np.round(
        rng.uniform(temp_spec.min_value, temp_spec.max_value, size=n_samples), 1
    )

    # AC probability rises naturally in warm weather while keeping ON/OFF coverage
    # across all temperature regimes.
    ac_probs = np.where(
        outside_temp_c >= p["ac_warm_threshold_c"],
        p["ac_prob_warm"],
        np.where(
            outside_temp_c >= p["ac_cold_threshold_c"],
            p["ac_prob_mild"],
            p["ac_prob_cold"],
        ),
    )
    ac_usage = rng.binomial(1, ac_probs).astype(np.int64)

    usable_energy_kwh = battery_capacity_kwh * p["usable_battery_factor"]
    consumption_kwh_per_km = compute_energy_consumption_kwh_per_km(
        avg_speed_kmh=avg_speed_kmh,
        vehicle_load_kg=vehicle_load_kg,
        outside_temp_c=outside_temp_c,
        ac_usage=ac_usage,
    )
    ideal_range_km = usable_energy_kwh / consumption_kwh_per_km

    # Controlled zero-mean trip-to-trip noise (wind, grade, driving smoothness)
    noise_km = rng.normal(0.0, ideal_range_km * p["range_noise_std_fraction"])
    range_km = np.round(
        np.maximum(p["min_range_km"], ideal_range_km + noise_km), 2
    )

    return pd.DataFrame(
        {
            "battery_capacity_kwh": battery_capacity_kwh,
            "avg_speed_kmh": avg_speed_kmh,
            "vehicle_load_kg": vehicle_load_kg,
            "outside_temp_c": outside_temp_c,
            "ac_usage": ac_usage,
            TARGET_COLUMN: range_km,
        },
        columns=DATASET_COLUMNS,
    )


def validate_dataset(df: pd.DataFrame) -> List[ValidationCheck]:
    """Run all 11 Phase 1 dataset validation checks and raise if any fail."""
    speed_spec = FEATURE_SPECS["avg_speed_kmh"]
    temp_spec = FEATURE_SPECS["outside_temp_c"]
    batt_spec = FEATURE_SPECS["battery_capacity_kwh"]
    load_spec = FEATURE_SPECS["vehicle_load_kg"]

    numeric_df = df.select_dtypes(include=[np.number])
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    inf_count = int(np.isinf(numeric_df.to_numpy()).sum())
    ac_values = set(df["ac_usage"].unique().tolist())

    checks = [
        ValidationCheck(
            name="Row count == 700",
            passed=len(df) == DATASET_SIZE,
            detail=f"Found {len(df)} rows (expected {DATASET_SIZE}).",
        ),
        ValidationCheck(
            name="Exact 6 required columns",
            passed=list(df.columns) == DATASET_COLUMNS,
            detail=f"Columns: {list(df.columns)}",
        ),
        ValidationCheck(
            name="No missing values",
            passed=missing_count == 0,
            detail=f"Total missing values: {missing_count}.",
        ),
        ValidationCheck(
            name="No duplicate records",
            passed=duplicate_count == 0,
            detail=f"Duplicate rows: {duplicate_count}.",
        ),
        ValidationCheck(
            name="No infinite values",
            passed=inf_count == 0,
            detail=f"Infinite numeric entries: {inf_count}.",
        ),
        ValidationCheck(
            name="Battery capacity non-negative and in bounds",
            passed=bool(
                (df["battery_capacity_kwh"] >= batt_spec.min_value).all()
                and (df["battery_capacity_kwh"] <= batt_spec.max_value).all()
                and (df["battery_capacity_kwh"] >= 0).all()
            ),
            detail=(
                f"Range [{df['battery_capacity_kwh'].min():.1f}, "
                f"{df['battery_capacity_kwh'].max():.1f}] kWh"
            ),
        ),
        ValidationCheck(
            name="Vehicle load non-negative and in bounds",
            passed=bool(
                (df["vehicle_load_kg"] >= load_spec.min_value).all()
                and (df["vehicle_load_kg"] <= load_spec.max_value).all()
                and (df["vehicle_load_kg"] >= 0).all()
            ),
            detail=(
                f"Range [{df['vehicle_load_kg'].min():.1f}, "
                f"{df['vehicle_load_kg'].max():.1f}] kg"
            ),
        ),
        ValidationCheck(
            name="Average speed within simulation limits",
            passed=bool(
                (df["avg_speed_kmh"] >= speed_spec.min_value).all()
                and (df["avg_speed_kmh"] <= speed_spec.max_value).all()
            ),
            detail=(
                f"Range [{df['avg_speed_kmh'].min():.1f}, "
                f"{df['avg_speed_kmh'].max():.1f}] km/h "
                f"(limits [{speed_spec.min_value}, {speed_spec.max_value}])"
            ),
        ),
        ValidationCheck(
            name="Outside temperature within simulation limits",
            passed=bool(
                (df["outside_temp_c"] >= temp_spec.min_value).all()
                and (df["outside_temp_c"] <= temp_spec.max_value).all()
            ),
            detail=(
                f"Range [{df['outside_temp_c'].min():.1f}, "
                f"{df['outside_temp_c'].max():.1f}] °C "
                f"(limits [{temp_spec.min_value}, {temp_spec.max_value}])"
            ),
        ),
        ValidationCheck(
            name="AC usage contains only 0 and 1",
            passed=ac_values.issubset(set(ALLOWED_AC_VALUES)) and len(ac_values) == 2,
            detail=f"Observed unique values: {sorted(ac_values)}",
        ),
        ValidationCheck(
            name="All range_km values are strictly positive",
            passed=bool((df[TARGET_COLUMN] > 0).all()),
            detail=(
                f"Min range_km: {df[TARGET_COLUMN].min():.2f} km, "
                f"Max range_km: {df[TARGET_COLUMN].max():.2f} km"
            ),
        ),
    ]

    failed = [c for c in checks if not c.passed]
    if failed:
        summary = "; ".join(f"{c.name}: {c.detail}" for c in failed)
        raise ValueError(f"Dataset validation failed: {summary}")

    return checks


def print_validation_report(checks: List[ValidationCheck]) -> None:
    """Print formatted validation results to stdout."""
    print("=" * 72)
    print("DATASET VALIDATION REPORT")
    print("=" * 72)
    for idx, check in enumerate(checks, start=1):
        status = "PASS" if check.passed else "FAIL"
        print(f"{idx:2d}. [{status}] {check.name} -> {check.detail}")
    print("=" * 72)


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Print basic summary diagnostics for the generated dataset."""
    print("\n" + "=" * 72)
    print("BASIC DATASET SUMMARY")
    print("=" * 72)
    print(f"Dataset Dimensions (rows, cols): {df.shape}")
    print(f"Column Names: {list(df.columns)}")
    print("\nData Types:")
    print(df.dtypes.to_string())

    print("\nMissing-Value Count per Column:")
    print(df.isna().sum().to_string())

    print("\nFirst Five Records:")
    print(df.head(5).to_string(index=False))

    print("\nLast Five Records:")
    print(df.tail(5).to_string(index=False))

    print("\nStatistical Summary:")
    print(df.describe().round(2).to_string())

    print(
        f"\nRange (km) -> Min: {df[TARGET_COLUMN].min():.2f} km | "
        f"Max: {df[TARGET_COLUMN].max():.2f} km | "
        f"Mean: {df[TARGET_COLUMN].mean():.2f} km"
    )

    ac_counts = df["ac_usage"].value_counts().sort_index()
    ac_pct = (ac_counts / len(df) * 100.0).round(2)
    print("\nAC ON/OFF Distribution:")
    for val in ALLOWED_AC_VALUES:
        label = "OFF (0)" if val == 0 else "ON  (1)"
        count = int(ac_counts.get(val, 0))
        pct = float(ac_pct.get(val, 0.0))
        print(f"  AC {label}: {count} trips ({pct:.2f}%)")
    print("=" * 72)


def save_dataset(df: pd.DataFrame, output_path: Path = DATASET_PATH) -> Path:
    """Persist validated synthetic dataset to CSV without index."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    """Generate, validate, save, and summarize the synthetic EV dataset."""
    df = generate_synthetic_trips(n_samples=DATASET_SIZE, seed=RANDOM_SEED)
    checks = validate_dataset(df)
    saved_path = save_dataset(df, DATASET_PATH)
    print(f"Saved synthetic dataset to: {saved_path}")
    print_validation_report(checks)
    print_dataset_summary(df)


if __name__ == "__main__":
    main()
