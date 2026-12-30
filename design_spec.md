# Design Specification — Electric Vehicle Range Estimator with a What-If Speed Chart

- **Case Study:** 115
- **Institute:** ITM Skills University
- **Subject:** Machine Learning Fundamentals
- **Module:** IX – Neural Networks & Model Deployment Basics
- **Phase:** Phase 0 (Design & Planning — No code, data, or model artifacts generated yet)

---

## 1. Workspace Inspection Summary

- **Inspected Workspace Path:** `/Users/janmeshravindrarohida/Documents/Electric Vehicle Range Estimator `
- **Current Status:** The workspace directory is completely empty (`0` existing files or subdirectories).
- **Implication:** This project will be built cleanly from scratch following the approved Phase 0 specification.

---

## 2. Project Overview & Problem Statement Alignment

An electric vehicle (EV) dealer wants a practical, customer-facing estimator that predicts how far an EV will travel on a full charge (`100%` State of Charge) under varying driving and environmental conditions.

To satisfy the case study strictly without scope creep:
- **Primary ML Algorithm:** Scikit-Learn `MLPRegressor` (Multi-Layer Perceptron Regressor). No alternative primary ML algorithm will be introduced.
- **Inputs (5 features):**
  1. Battery capacity
  2. Average speed
  3. Vehicle load
  4. Outside temperature
  5. Air-conditioner usage (ON/OFF)
- **Output (Target):** Predicted vehicle range in kilometres (`km`).
- **Interactive Interface:** A Streamlit web application with sliders for the four numeric inputs, a checkbox for air-conditioner usage, a single-point range prediction, and a **What-If Speed Chart** rendered with `st.line_chart()` sweeping average speed from `20 km/h` to `100 km/h` with all other inputs fixed.
- **Explicit Exclusions:** No user login/authentication, database, payment processing, external telematics/weather API integration, or unrelated features.

---

## 3. Feature Roles & Prediction Target

| # | Feature Name (UI Label) | Schema Column | Data Type | Unit | Role in EV Range Physics & Modeling |
|---|---|---|---|---|---|
| 1 | Battery capacity | `battery_capacity_kwh` | `float` | `kWh` | Represents total onboard energy storage capacity on a full charge. Higher capacity increases available energy proportionally, raising achievable range. |
| 2 | Average speed | `avg_speed_kmh` | `float` | `km/h` | Governs aerodynamic drag (which scales with $v^2$) and trip duration for fixed auxiliary loads (which scales with $1/v$). Produces a non-linear efficiency curve where both very low speeds and high highway speeds reduce range relative to moderate speeds. |
| 3 | Vehicle load | `vehicle_load_kg` | `float` | `kg` | Represents payload (passengers + cargo) added to vehicle curb mass. Higher mass increases rolling resistance and inertial energy demand, lowering range. |
| 4 | Outside temperature | `outside_temp_c` | `float` | `°C` | Affects battery electrochemical internal resistance and cabin/battery thermal management overhead. Cold temperatures noticeably decrease effective range; mild temperatures (~20–25 °C) yield peak efficiency; high heat increases cooling overhead. |
| 5 | Air-conditioner usage | `ac_usage` | `int` (UI: `bool`) | Binary (`0` = OFF, `1` = ON) | Represents auxiliary HVAC compressor/blower power draw. Because HVAC draws continuous power ($kW$), its per-kilometre energy impact ($kWh/km$) is larger at lower speeds and warmer/extreme ambient temperatures, reducing range when ON. |
| **Target** | **Vehicle range** | **`range_km`** | **`float`** | **`km`** | **Predicted total distance the EV can travel on a full charge under the given 5 conditions.** |

---

## 4. Proposed Dataset Schema

The synthetic dataset (`data/ev_trips_synthetic.csv`) will contain **700 rows** (meeting the requirement of approximately 700 trips) and **6 columns** (`5` input features + `1` target):

| Column Name | Dtype | Unit | Proposed Range / Domain | Nullable | Notes |
|---|---|---|---|---|---|
| `battery_capacity_kwh` | `float64` | `kWh` | `40.0` to `100.0` | No | Covers compact city EVs through long-range SUVs/sedans. |
| `avg_speed_kmh` | `float64` | `km/h` | `20.0` to `110.0` | No | Fully covers and slightly brackets the `20–100 km/h` What-If speed chart domain so predictions stay strictly in-distribution. |
| `vehicle_load_kg` | `float64` | `kg` | `75.0` to `500.0` | No | Driver alone (~75 kg) up to 4–5 passengers + luggage (~500 kg). |
| `outside_temp_c` | `float64` | `°C` | `-5.0` to `45.0` | No | Covers winter cold through hot summer dealer operating environments. |
| `ac_usage` | `int64` | `0` or `1` | `{0, 1}` | No | `0` = AC OFF, `1` = AC ON; modeled with realistic correlation to higher ambient temperatures plus randomized usage. |
| `range_km` | `float64` | `km` | `> 0` (typically ~`120` to `650`) | No | Target variable computed from a documented physics-inspired energy model + controlled noise. |

> [!IMPORTANT]
> **Synthetic Data Distinction:** All rows in `data/ev_trips_synthetic.csv` are synthetically generated for educational modeling and dealer estimation prototyping. They are explicitly labeled and documented as synthetic—not real-world telematics or OEM-certified WLTP/EPA measurements.

---

## 5. Synthetic Data Generation Strategy

To ensure `MLPRegressor` learns meaningful, physically coherent non-linear relationships rather than arbitrary formulas:

1. **Reproducibility:** Fix `RANDOM_SEED = 42` for NumPy (`np.random.default_rng(42)`) across data generation, splitting, and model training.
2. **Feature Sampling:**
   - Sample `battery_capacity_kwh`, `avg_speed_kmh`, `vehicle_load_kg`, and `outside_temp_c` across realistic continuous uniform/truncated distributions covering the full dealer slider domains.
   - Sample `ac_usage` as binary `{0, 1}` with higher probability of `1` at warmer temperatures (e.g., `> 24 °C`) while keeping both ON and OFF examples well-represented across temperatures so the network isolates the AC effect cleanly.
3. **Physics-Inspired Energy Consumption Model ($kWh/km$):**
   - **Usable Battery Energy ($kWh$):** $E_{\text{usable}} = \text{battery\_capacity\_kwh} \times \eta_{\text{usable}}$ (e.g., `0.92` usable buffer factor).
   - **Base & Rolling Resistance Consumption:** Baseline drivetrain + rolling resistance consumption increases linearly with `vehicle_load_kg`.
   - **Speed-Dependent Consumption Curve:**
     - **Aerodynamic Drag:** Scales quadratically with speed ($\propto v^2$), making highway speeds (`80–110 km/h`) significantly less efficient.
     - **Low-Speed Overhead:** Fixed baseline electronics/drivetrain idle draw ($P_{\text{base}} / v$) increases per-km consumption at very low speeds (`20–30 km/h`), yielding peak EV efficiency around `45–60 km/h`.
   - **Temperature Efficiency Multiplier:** Optimal efficiency near `22 °C`. Deviations below `22 °C` apply a stronger penalty (battery chemistry + heating/thermal conditioning losses) than moderate deviations above `22 °C`.
   - **Air-Conditioner Penalty:** When `ac_usage == 1`, add continuous HVAC power draw ($P_{\text{ac}}$ in kW, scaled modestly when ambient temperature is hot), converted to per-km consumption via $P_{\text{ac}} / v$.
   - **Range Calculation & Noise:**
     $$\text{range}_{\text{ideal}} = \frac{E_{\text{usable}}}{\text{consumption}_{\text{kwh\_per\_km}}}$$
     Add small, zero-mean Gaussian noise ($\sigma \approx 8\text{–}12\text{ km}$ or proportional $\sim 2.5\%$ noise) representing minor unmodeled trip variability (wind gusts, mild road grade, traffic smoothness), and enforce a safe lower bound (`range_km > 0`).
4. **Sanity Verification:** During Phase 1/2, verify dataset statistics, correlations, and monotonic expectations (e.g., higher battery capacity increases range; AC ON lowers range; high speed lowers range).

---

## 6. Preprocessing, Model Training & Evaluation Approach

1. **Train/Test Split:**
   - Split the 700-trip dataset into **80% training (560 trips)** and **20% test (140 trips)** using `train_test_split(..., test_size=0.20, random_state=42)`.
2. **Leakage-Free Feature Scaling:**
   - Use `StandardScaler` exclusively inside a Scikit-Learn `Pipeline([('scaler', StandardScaler()), ('regressor', MLPRegressor(...))])`.
   - Fit `StandardScaler` **only** on `X_train`. The test set (`X_test`) and future Streamlit inference inputs are transformed using the training-set mean and standard deviation.
3. **Model Architecture (`MLPRegressor`):**
   - Multi-layer Perceptron Regressor with 2 hidden layers (e.g., `hidden_layer_sizes=(64, 32)`), `activation='relu'`, `solver='adam'`, L2 regularization (`alpha`), `max_iter=1500` (or `2000`), `early_stopping=True` (using an internal validation fraction of training data), and `random_state=42`.
   - Hyperparameter refinement (if needed) will be performed strictly on the training split without peeking at `X_test`/`y_test`.
4. **Evaluation Metric & Error Analysis:**
   - **Primary Metric:** Test **Mean Absolute Error (MAE)** in kilometres (`km`).
   - **Secondary Diagnostics (Jupyter Notebook):** Training MAE vs. Test MAE (overfitting check), RMSE (km), $R^2$, loss curve inspection, predicted vs. actual scatter plot, and residual error analysis across speed, load, temperature, and AC usage slices.

---

## 7. Streamlit Application & What-If Speed Chart Specification

### 7.1 UI Controls
- **Sliders (`st.slider`) for numerical inputs:**
  1. Battery Capacity (`kWh`): `40` to `100` (e.g., default `60`, step `1` or `5`)
  2. Average Speed (`km/h`): `20` to `100` (e.g., default `60`, step `1` or `5`)
  3. Vehicle Load (`kg`): `75` to `500` (e.g., default `150`, step `25`)
  4. Outside Temperature (`°C`): `-5` to `45` (e.g., default `22`, step `1`)
- **Checkbox (`st.checkbox`) for air-conditioner usage:**
  - Air-Conditioner Usage (`ON` when checked -> `1`, `OFF` when unchecked -> `0`).

### 7.2 Single-Point Prediction Display
- Displays the predicted range in kilometres (`km`) clearly (e.g., via `st.metric`) along with a summary of the selected driving conditions.

### 7.3 What-If Speed Chart (`st.line_chart()`)
- Holds `battery_capacity_kwh`, `vehicle_load_kg`, `outside_temp_c`, and `ac_usage` fixed at the user's current selections.
- Generates a range of speeds from **`20` to `100 km/h`** (e.g., 1 km/h increments: `20, 21, ..., 100` -> 81 points).
- Runs batch inference through the exact same saved `Pipeline` (`StandardScaler` + `MLPRegressor`).
- Displays the resulting Speed (`km/h`) vs. Predicted Range (`km`) curve using `st.line_chart()`.

### 7.4 Real-World Variance Explanation (Mandatory Deliverable #6)
- Both the Streamlit app and project documentation (`README.md` / notebook) will include a concise, customer-friendly explanation of why real-world range may differ from the estimate:
  - Elevation changes / hilly terrain and regenerative braking efficiency.
  - Headwinds, rain, snow, and wet road rolling resistance.
  - Aggressive acceleration/braking vs. steady average speed.
  - Tire pressure, tire wear, and roof racks/external drag.
  - Battery aging/degradation (State of Health < 100%) and extreme pre-conditioning loads.
  - Synthetic training data approximations vs. specific vehicle aerodynamics.

---

## 8. Testing & Validation Strategy

1. **Dataset Validation Tests:**
   - Assert ~700 rows (`700` exact), 6 expected columns, zero missing/infinite values, all values within schema bounds, and `range_km > 0`.
   - Assert directional sensibility (e.g., holding other features fixed in synthetic generator, higher battery capacity gives higher range; AC ON gives lower range than AC OFF).
2. **ML Pipeline & Leakage Checks:**
   - Assert scaler statistics (`mean_`, `scale_`) match `X_train` and not the full dataset.
   - Assert `MLPRegressor` converged cleanly and achieves low Test MAE in km (target benchmark documented during Phase 2, e.g., Test MAE well within ~`10–15 km`, consistent with synthetic noise floor).
3. **Persistence & Inference Consistency Tests:**
   - Verify `joblib.load()` restores the exact `Pipeline` and produces bit-for-bit identical predictions on test samples compared to the in-memory trained pipeline.
   - Verify What-If speed sweep produces finite positive predictions across `20–100 km/h` and displays a physically coherent curve without erratic spikes.
4. **UI & Deliverable Verification:**
   - Run Streamlit locally and verify sliders, checkbox, prediction metric, and `st.line_chart()` render cleanly with zero runtime errors.
   - Capture 3 screenshots demonstrating predictions at three distinct speeds (e.g., low speed `30 km/h`, moderate speed `60 km/h`, high speed `95 km/h`).

---

## 9. Proposed Project Folder Structure

Mapped directly to the active workspace root (`/Users/janmeshravindrarohida/Documents/Electric Vehicle Range Estimator `), refining the suggested template so the workspace itself serves as the `ev-range-estimator/` project root without redundant nesting:

```text
Electric Vehicle Range Estimator/
├── data/
│   └── ev_trips_synthetic.csv          # Generated 700-trip synthetic dataset
├── notebooks/
│   └── 01_ev_range_training_and_eda.ipynb  # EDA, training, test MAE, error analysis
├── models/
│   ├── ev_range_mlp_pipeline.joblib    # Saved Scikit-Learn Pipeline (StandardScaler + MLPRegressor)
│   └── model_metadata.json             # Feature order, seed, train/test MAE, schema metadata
├── src/
│   ├── __init__.py
│   ├── config.py                       # Shared constants, schema, feature names, random seed
│   ├── data_generator.py               # Deterministic synthetic dataset generator
│   ├── train.py                        # Leakage-free training, evaluation, and model export
│   └── predict.py                      # Shared inference & What-If speed curve helper
├── screenshots/
│   ├── prediction_low_speed.png        # Deliverable screenshot #1 (e.g., 30 km/h)
│   ├── prediction_medium_speed.png     # Deliverable screenshot #2 (e.g., 60 km/h)
│   └── prediction_high_speed.png       # Deliverable screenshot #3 (e.g., 95 km/h)
├── tests/
│   └── test_pipeline.py                # Automated data, leakage, persistence, and inference tests
├── app.py                              # Streamlit web application
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Setup, usage, assumptions, real-world caveats
├── design_spec.md                      # Phase 0 design specification (this file)
├── architecture.md                     # Phase 0 system architecture & workflow
└── implementation_plan.md              # Phase 0 phased execution plan
```

---

## 10. Documented Assumptions (Unspecified in Original Problem Statement)

Because the case study prompt leaves several engineering parameters open, the following explicit assumptions are adopted and will remain documented in `README.md` and the training notebook:

| Area | Unspecified Detail | Adopted Assumption | Rationale |
|---|---|---|---|
| Dataset Size | "Approximately 700 trips" | Exactly `700` rows | Meets requirement cleanly and yields exact `560 / 140` 80/20 split. |
| Feature Units | Units not explicitly listed for all inputs | `kWh`, `km/h`, `kg`, `°C`, `{0, 1}` | Standard SI/metric EV units matching output in `km`. |
| Feature Bounds | Numeric ranges not specified | Battery `40–100 kWh`; Speed `20–110 km/h` (UI `20–100`); Load `75–500 kg`; Temp `-5–45 °C` | Covers realistic passenger EVs and full What-If chart domain without extrapolation. |
| Usable Battery | Gross vs. usable capacity | `92%` usable capacity factor | Reflects standard EV BMS top/bottom reserve buffers. |
| Physics Constants | Exact energy coefficients | Calibrated synthetic EV consumption curve (~`0.14–0.28 kWh/km` nominal) + `~2.5%` Gaussian noise | Produces realistic `150–600+ km` ranges and non-linear speed/temp dynamics suitable for MLP learning. |
| Train/Test Split | Split ratio & seed | `80%` train / `20%` test, `random_state=42` | Standard ML split providing 140 unseen test trips for reliable MAE. |
| Scaling & Persistence | How scaler & model are stored | Single Scikit-Learn `Pipeline` (`StandardScaler` + `MLPRegressor`) saved via `joblib` | Prevents train/inference skew and guarantees identical feature scaling. |
| What-If Speed Step | Step granularity for `20–100 km/h` | `1 km/h` increments (81 points) | Smooth curve in `st.line_chart()` with negligible inference latency (<5 ms). |
| Real-World Data | Whether real telemetry is included | Purely synthetic dataset | Keeps project transparent and faithful to dataset requirements. |
