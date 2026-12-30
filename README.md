# Electric Vehicle Range Estimator with a What-If Speed Chart

**Case Study:** 115  
**Institute:** ITM Skills University  
**Subject:** Machine Learning Fundamentals  
**Module:** IX – Neural Networks & Model Deployment Basics  

---

## Project Objective & Problem Statement

An electric vehicle (EV) dealer wants to tell customers how far an electric vehicle will run on a full charge under different driving and environmental conditions. This project builds an end-to-end machine learning estimator using Scikit-Learn's `MLPRegressor` and a Streamlit web application with interactive input controls and a **What-If Speed Chart** (`20–100 km/h`).

- **Input Features (5):** Battery capacity (`kWh`), Average speed (`km/h`), Vehicle load (`kg`), Outside temperature (`°C`), and Air-conditioner usage (`ON`/`OFF`).
- **Target Variable (1):** Predicted vehicle driving range in kilometres (`range_km`).

---

## Current Development Status

- **Phase 0 (Completed):** Workspace inspection, design specification ([design_spec.md](design_spec.md)), system architecture ([architecture.md](architecture.md)), and phased plan ([implementation_plan.md](implementation_plan.md)).
- **Phase 1 (Completed):** Project structure, Python dependencies, centralized configuration (`src/config.py`), and reproducible synthetic dataset generation & validation (`src/data_generator.py` -> `data/ev_trips_synthetic.csv`).
- **Phase 2 (Completed):** Exploratory Data Analysis, leakage-free `StandardScaler` + `MLPRegressor` training (`src/train.py`), Test MAE evaluation, Joblib pipeline persistence (`models/ev_range_pipeline.joblib`), and executed error-analysis notebook (`notebooks/01_ev_range_training_and_eda.ipynb`).
- **Phase 3 (Completed):** Streamlit-independent prediction module (`src/predict.py`) and interactive Streamlit dealership web application (`app.py`) with single-point range estimation, What-If speed analysis (`20–100 km/h` via `st.line_chart()`), and real-world range caveats.
- **Phase 4 (Completed):** Automated `pytest` test suite (`tests/`), live browser verification via Playwright, and three genuine demo screenshots (`screenshots/ev_range_demo_30kmh.png`, `screenshots/ev_range_demo_60kmh.png`, `screenshots/ev_range_demo_90kmh.png`).

---

## Technologies Used

- **Python 3.12**
- **NumPy** (`default_rng` with seed `42` and vectorized physics equations)
- **Pandas** (tabular dataset generation, validation, and inference DataFrames)
- **Scikit-Learn** (`train_test_split`, `StandardScaler`, `Pipeline`, `MLPRegressor`, `mean_absolute_error`)
- **Matplotlib & Seaborn** (EDA histograms, heatmaps, scatter plots, and residual error analysis)
- **Jupyter Notebook** (`notebooks/01_ev_range_training_and_eda.ipynb`)
- **Joblib** (serializing and loading the fitted preprocessing + model pipeline)
- **Streamlit** (`app.py` interactive UI with `st.slider`, `st.checkbox`, `st.metric`, and `st.line_chart()`)
- **Pytest** (automated dataset, pipeline, prediction, reload, and Streamlit `AppTest` suite)
- **Playwright** (live browser verification and screenshot capture of the running Streamlit app)

---

## Dataset Description (`data/ev_trips_synthetic.csv`)

- **Size:** Exactly **700** synthetic EV trip records (`0` missing values, `0` duplicates).
- **Random Seed:** `42` (fully reproducible).
- **Important Notice:** All records are **synthetically generated** using a documented, physics-inspired energy-consumption model. They do not represent real-world manufacturer (OEM) telemetry or certified WLTP/EPA test measurements.

### Schema & Units

| Column | Type | Unit | Simulation Range | UI Slider / Control |
|---|---|---|---|---|
| `battery_capacity_kwh` | `float` | `kWh` | `40.0` – `100.0` | `st.slider` (`40–100 kWh`, default `75`) |
| `avg_speed_kmh` | `float` | `km/h` | `20.0` – `110.0` | `st.slider` (`20–100 km/h`, default `60`) |
| `vehicle_load_kg` | `float` | `kg` | `75.0` – `500.0` | `st.slider` (`75–500 kg`, default `150`) |
| `outside_temp_c` | `float` | `°C` | `-5.0` – `45.0` | `st.slider` (`-5–45 °C`, default `22`) |
| `ac_usage` | `int` | `0` / `1` | `{0, 1}` | `st.checkbox` (`Air Conditioner ON/OFF`, default `OFF`) |
| `range_km` *(Target)* | `float` | `km` | `> 0` | Predicted via `st.metric()` & `st.line_chart()` |

---

## Machine Learning Methodology & Evaluation Results

- **Primary Algorithm:** `sklearn.neural_network.MLPRegressor` (`hidden_layer_sizes=(32, 16)`, `activation="relu"`, `solver="adam"`, `alpha=0.001`, `learning_rate_init=0.001`, `max_iter=2000`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=30`, `random_state=42`).
- **Train-Test Split:** `80:20` split (`560` training records, `140` testing records) using `random_state=42`.
- **Leakage-Free Preprocessing:** `StandardScaler` is wrapped inside a Scikit-Learn `Pipeline` and fitted **strictly on `X_train`**, transforming `X_test` and Streamlit inference inputs using training statistics only. Target `range_km` remains unscaled in kilometres.
- **Evaluated Performance (Measured Against Synthetic Data):**
  - **Training MAE:** `8.45 km` *(evaluated on 560 synthetic training trips)*
  - **Test MAE:** `10.34 km` *(evaluated on 140 unseen synthetic test trips; primary metric)*
  - **Saved Model Artifact:** `models/ev_range_pipeline.joblib` (accompanied by `models/model_metadata.json`)

> **Disclaimer:** All MAE metrics above were measured strictly against **synthetic test data** generated by the simulation model. This model has **not** been validated on real-world road telemetry, and real-world EV range can differ due to traffic, road gradients, driving style, battery aging/health, tyre pressure, weather, and additional electrical accessories.

---

## Streamlit Application & Demo Evidence (`app.py` & `screenshots/`)

### Prediction Workflow
1. `app.py` loads and caches `models/ev_range_pipeline.joblib` once per session using `@st.cache_resource` and `src.predict.load_model()`.
2. User selections from the four `st.slider` controls and one `st.checkbox` (`0` = OFF, `1` = ON) are validated and assembled by `src.predict.prepare_input_dataframe()` in exact `FEATURE_COLUMNS` order.
3. `src.predict.predict_range()` passes the input DataFrame through the saved `Pipeline` (`StandardScaler` + `MLPRegressor`) and displays **Estimated Driving Range** (`XXX.X km`) via `st.metric()`.
4. `src.predict.predict_range_curve()` fixes battery capacity, vehicle load, outside temperature, and AC status while sweeping average speed from **`20` to `100 km/h`** in **`1 km/h`** steps (`81` predictions from the saved `MLPRegressor` pipeline), rendered via `st.line_chart()`.

### Captured Demo Screenshots (Fixed: `75 kWh`, `150 kg`, `22 °C`, `AC OFF`)
- `screenshots/ev_range_demo_30kmh.png` — Average Speed `30 km/h` -> Predicted Range: **`403.0 km`**
- `screenshots/ev_range_demo_60kmh.png` — Average Speed `60 km/h` -> Predicted Range: **`386.5 km`**
- `screenshots/ev_range_demo_90kmh.png` — Average Speed `90 km/h` -> Predicted Range: **`316.1 km`**

### Real-World Range Limitations (`Why Actual EV Range May Differ`)
Actual on-road EV range can differ from the estimator's output due to:
- Traffic congestion and frequent stop-and-go acceleration
- Road surface conditions and elevation/slope changes
- Individual driving style and regenerative braking behavior
- Battery health and pack degradation over age
- Tyre pressure and tyre rolling resistance
- Weather variations (headwinds, rain, snow, ambient extremes)
- Additional electrical accessories and external cargo drag

---

## Automated Testing (`tests/`)

Executed with `.venv/bin/python -m pytest tests/ -v`:
- **Total Tests:** `19` (`19 passed`, `0 failed`, `0` skipped)
- **Coverage:**
  - `tests/test_data.py`: CSV existence, `700` rows, `6` columns, zero missing/duplicates/infinities, bounds, `ac_usage` `{0, 1}`, and positive `range_km`.
  - `tests/test_pipeline.py`: Saved pipeline existence, `StandardScaler` + `MLPRegressor` steps, exact feature order, training-only scaler mean verification (no leakage), and round-trip reload equivalence.
  - `tests/test_predict.py`: Single-point `predict_range()` valid/invalid inputs and `predict_range_curve()` (`81` points `20–100 km/h`, fixed non-speed features, consistency with `predict_range()` at `60 km/h`).
  - `tests/test_app.py`: Streamlit `AppTest` verification for widgets, metric, Vega-Lite chart, real-world disclaimer, and dynamic updates.

---

## Complete Project Structure

```text
Electric Vehicle Range Estimator/
├── data/
│   └── ev_trips_synthetic.csv
├── notebooks/
│   └── 01_ev_range_training_and_eda.ipynb
├── models/
│   ├── ev_range_pipeline.joblib
│   └── model_metadata.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   ├── train.py
│   └── predict.py
├── screenshots/
│   ├── ev_range_demo_30kmh.png
│   ├── ev_range_demo_60kmh.png
│   └── ev_range_demo_90kmh.png
├── tests/
│   ├── __init__.py
│   ├── test_app.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   └── test_predict.py
├── app.py
├── design_spec.md
├── architecture.md
├── implementation_plan.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Usage Instructions

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate the Synthetic Dataset
```bash
.venv/bin/python -m src.data_generator
```

### 3. Train & Evaluate the `MLPRegressor` Pipeline
```bash
.venv/bin/python -m src.train
```

### 4. Open the Jupyter Notebook
```bash
.venv/bin/jupyter notebook notebooks/01_ev_range_training_and_eda.ipynb
```

### 5. Run the Automated Test Suite
```bash
.venv/bin/python -m pytest tests/ -v
```

### 6. Launch the Streamlit Application
```bash
streamlit run app.py
```
*(Or `.venv/bin/streamlit run app.py` when using the project virtual environment.)*
