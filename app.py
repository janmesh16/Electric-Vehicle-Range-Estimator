"""Streamlit web application for Case Study 115: Electric Vehicle Range Estimator.

Provides an EV dealership interface powered by the pre-trained Scikit-Learn
MLPRegressor pipeline (models/ev_range_pipeline.joblib), featuring interactive
input controls, single-point range estimation in kilometres, a dynamic What-If
Speed Chart (20-100 km/h), and an explanation of real-world range variance.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from src.config import FEATURE_SPECS
from src.predict import load_model, predict_range, predict_range_curve

st.set_page_config(
    page_title="Electric Vehicle Range Estimator",
    layout="wide",
)


@st.cache_resource
def get_trained_pipeline() -> Pipeline:
    """Load and cache the saved StandardScaler + MLPRegressor pipeline once."""
    return load_model()


def main() -> None:
    """Render the Electric Vehicle Range Estimator Streamlit application."""
    st.title("Electric Vehicle Range Estimator")
    st.subheader("AI-Powered EV Driving Range Prediction")
    st.caption(
        "Case Study 115 — Interactive dealership estimator powered by a saved "
        "Scikit-Learn MLPRegressor pipeline trained on synthetic EV trip data."
    )

    try:
        pipeline = get_trained_pipeline()
    except FileNotFoundError as exc:
        st.error(f"Model file missing: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error while loading the trained model: {exc}")
        st.stop()

    batt_spec = FEATURE_SPECS["battery_capacity_kwh"]
    speed_spec = FEATURE_SPECS["avg_speed_kmh"]
    load_spec = FEATURE_SPECS["vehicle_load_kg"]
    temp_spec = FEATURE_SPECS["outside_temp_c"]

    controls_col, results_col = st.columns([1, 1.4], gap="large")

    with controls_col:
        st.markdown("### Vehicle & Trip Inputs")
        battery_capacity_kwh = st.slider(
            label="Battery Capacity (kWh)",
            min_value=int(batt_spec.ui_min_value),
            max_value=int(batt_spec.ui_max_value),
            value=75,
            step=1,
            help=batt_spec.description,
        )
        avg_speed_kmh = st.slider(
            label="Average Speed (km/h)",
            min_value=int(speed_spec.ui_min_value),
            max_value=int(speed_spec.ui_max_value),
            value=60,
            step=1,
            help=speed_spec.description,
        )
        vehicle_load_kg = st.slider(
            label="Vehicle Load (kg)",
            min_value=int(load_spec.ui_min_value),
            max_value=int(load_spec.ui_max_value),
            value=150,
            step=5,
            help=load_spec.description,
        )
        outside_temp_c = st.slider(
            label="Outside Temperature (°C)",
            min_value=int(temp_spec.ui_min_value),
            max_value=int(temp_spec.ui_max_value),
            value=22,
            step=1,
            help=temp_spec.description,
        )
        ac_on = st.checkbox(
            label="Air Conditioner ON/OFF",
            value=False,
            help="Check when cabin air conditioning is active (1 = ON, 0 = OFF).",
        )
        ac_usage = 1 if ac_on else 0

    try:
        estimated_range_km = predict_range(
            pipeline=pipeline,
            battery_capacity_kwh=battery_capacity_kwh,
            avg_speed_kmh=avg_speed_kmh,
            vehicle_load_kg=vehicle_load_kg,
            outside_temp_c=outside_temp_c,
            ac_usage=ac_usage,
        )
        speed_curve_df = predict_range_curve(
            pipeline=pipeline,
            battery_capacity_kwh=battery_capacity_kwh,
            vehicle_load_kg=vehicle_load_kg,
            outside_temp_c=outside_temp_c,
            ac_usage=ac_usage,
            min_speed=20,
            max_speed=100,
            step=1,
        )
    except ValueError as exc:
        st.error(f"Invalid input parameter: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Prediction failed unexpectedly: {exc}")
        st.stop()

    with results_col:
        st.metric(
            label="Estimated Driving Range",
            value=f"{estimated_range_km:.1f} km",
        )

        st.markdown("#### Selected Vehicle Configuration")
        config_summary = pd.DataFrame(
            [
                {
                    "Battery Capacity": f"{battery_capacity_kwh} kWh",
                    "Average Speed": f"{avg_speed_kmh} km/h",
                    "Vehicle Load": f"{vehicle_load_kg} kg",
                    "Outside Temp": f"{outside_temp_c} °C",
                    "Air Conditioner": "ON (1)" if ac_usage == 1 else "OFF (0)",
                }
            ]
        )
        st.dataframe(config_summary, width="stretch", hide_index=True)

        st.markdown("### What-If Analysis: Range vs Speed")
        st.caption(
            "Predicted full-charge range across speeds from 20 to 100 km/h "
            "(1 km/h steps, 81 points) with battery capacity, vehicle load, "
            "outside temperature, and AC status held fixed."
        )
        st.line_chart(
            data=speed_curve_df,
            x="avg_speed_kmh",
            y="predicted_range_km",
            x_label="Average Speed (km/h)",
            y_label="Predicted Range (km)",
        )

    st.divider()
    st.markdown("### Why Actual EV Range May Differ")
    st.markdown(
        """
Real-world driving range on the road can vary from this estimate due to factors not captured by the five model inputs:
- **Traffic and frequent acceleration:** Stop-and-go congestion and repeated hard acceleration consume more energy than steady cruising.
- **Road conditions and slopes:** Steep climbs, rough surfaces, wet/snowy pavement, and gravel increase rolling and traction resistance.
- **Driving style:** Smooth throttle modulation and effective regenerative braking extend range compared to aggressive driving.
- **Battery health and age:** Older battery packs with lower State of Health (SoH) hold less usable energy than a new pack.
- **Tyre pressure:** Under-inflated tyres increase rolling resistance and reduce efficiency.
- **Weather and temperature variations:** Strong headwinds, rain, snow, and sudden ambient swings increase aerodynamic and thermal loads.
- **Additional electrical accessories:** Cabin seat heaters, defrosters, infotainment, lighting, and external cargo racks draw extra power.

> **Disclaimer:** This application provides an **educational estimate based on synthetic training data** (`MLPRegressor` Test MAE: `10.34 km` on synthetic test trips). It is **not** a manufacturer-certified range measurement and has **not** been validated on actual road telemetry.
"""
    )


if __name__ == "__main__":
    main()
