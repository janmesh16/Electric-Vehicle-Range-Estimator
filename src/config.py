"""Centralized configuration for Case Study 115: Electric Vehicle Range Estimator.

All feature names, target names, paths, simulation bounds, random seeds, and
physics-inspired synthetic data generation assumptions live here so later phases
(training, inference, testing, and Streamlit UI) share a single contract.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"

DATASET_PATH: Path = DATA_DIR / "ev_trips_synthetic.csv"
MODEL_PIPELINE_PATH: Path = MODELS_DIR / "ev_range_pipeline.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Reproducibility & Dataset Size
# ---------------------------------------------------------------------------
DATASET_SIZE: int = 700
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Schema Contract
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: List[str] = [
    "battery_capacity_kwh",
    "avg_speed_kmh",
    "vehicle_load_kg",
    "outside_temp_c",
    "ac_usage",
]
TARGET_COLUMN: str = "range_km"
DATASET_COLUMNS: List[str] = [*FEATURE_COLUMNS, TARGET_COLUMN]


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing bounds and measurement units for a feature."""

    name: str
    unit: str
    min_value: float
    max_value: float
    ui_min_value: float
    ui_max_value: float
    description: str


FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "battery_capacity_kwh": FeatureSpec(
        name="Battery Capacity",
        unit="kWh",
        min_value=40.0,
        max_value=100.0,
        ui_min_value=40.0,
        ui_max_value=100.0,
        description="Total gross battery pack capacity on a full charge.",
    ),
    "avg_speed_kmh": FeatureSpec(
        name="Average Speed",
        unit="km/h",
        min_value=20.0,
        max_value=110.0,
        ui_min_value=20.0,
        ui_max_value=100.0,
        description=(
            "Average trip cruising speed. Training range extends to 110 km/h "
            "so the 20-100 km/h What-If curve remains strictly in-distribution."
        ),
    ),
    "vehicle_load_kg": FeatureSpec(
        name="Vehicle Load",
        unit="kg",
        min_value=75.0,
        max_value=500.0,
        ui_min_value=75.0,
        ui_max_value=500.0,
        description="Passenger and cargo payload added to vehicle curb mass.",
    ),
    "outside_temp_c": FeatureSpec(
        name="Outside Temperature",
        unit="°C",
        min_value=-5.0,
        max_value=45.0,
        ui_min_value=-5.0,
        ui_max_value=45.0,
        description="Ambient outside air temperature.",
    ),
    "ac_usage": FeatureSpec(
        name="Air-Conditioner Usage",
        unit="binary (0=OFF, 1=ON)",
        min_value=0.0,
        max_value=1.0,
        ui_min_value=0.0,
        ui_max_value=1.0,
        description="Auxiliary cabin air-conditioning status (0 = OFF, 1 = ON).",
    ),
}

ALLOWED_AC_VALUES: Tuple[int, int] = (0, 1)

# ---------------------------------------------------------------------------
# Physics-Inspired Synthetic Data Simulation Parameters (Documented Assumptions)
# ---------------------------------------------------------------------------
# The problem statement does not prescribe exact physical coefficients. These
# calibrated parameters produce realistic passenger-EV ranges (~120 to ~620 km)
# with smooth, physically coherent non-linear relationships.
SIMULATION_PARAMS: Dict[str, float] = {
    # 92% of gross battery capacity is usable between BMS top/bottom buffers.
    "usable_battery_factor": 0.92,
    # Base drivetrain and curb-mass rolling resistance consumption (kWh/km).
    "base_consumption_kwh_per_km": 0.115,
    # Additional rolling resistance & inertial consumption per kg of payload.
    "load_penalty_kwh_per_km_per_kg": 0.00008,
    # Quadratic aerodynamic drag coefficient multiplied by speed^2 (kWh/km).
    "aero_drag_coeff": 0.0000095,
    # Baseline non-HVAC electronics/auxiliary power draw (kW), adding P/v per km.
    "aux_base_power_kw": 0.90,
    # Mild ambient temperature (°C) where battery chemistry is most efficient.
    "optimal_temp_c": 22.0,
    # Fractional consumption penalty per °C below optimal_temp_c.
    "cold_temp_penalty_per_c": 0.009,
    # Fractional consumption penalty per °C above optimal_temp_c.
    "hot_temp_penalty_per_c": 0.004,
    # Base cabin AC compressor/blower power draw when ac_usage == 1 (kW).
    "ac_base_power_kw": 1.80,
    # Extra AC cooling draw per °C above optimal_temp_c (kW/°C).
    "ac_hot_extra_kw_per_c": 0.04,
    # Extra HVAC defog/conditioning draw per °C below 15 °C when AC is ON (kW/°C).
    "ac_cold_extra_kw_per_c": 0.02,
    "ac_cold_threshold_c": 15.0,
    # Ambient temperature threshold (°C) above which AC is more likely to be ON.
    "ac_warm_threshold_c": 24.0,
    "ac_prob_warm": 0.78,
    "ac_prob_mild": 0.42,
    "ac_prob_cold": 0.25,
    # Controlled trip-to-trip relative Gaussian noise (2.5% of ideal range).
    "range_noise_std_fraction": 0.025,
    # Safety floor so noisy range values always remain strictly positive (km).
    "min_range_km": 20.0,
}

# ---------------------------------------------------------------------------
# Model Training & Evaluation Configuration (Phase 2)
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.20

MLP_PARAMS: Dict[str, Any] = {
    "hidden_layer_sizes": (32, 16),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.001,
    "learning_rate_init": 0.001,
    "max_iter": 2000,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 30,
    "random_state": RANDOM_SEED,
}
