# System Architecture & ML Workflow — Electric Vehicle Range Estimator

- **Case Study:** 115 — Electric Vehicle Range Estimator with a What-If Speed Chart
- **Primary Model:** Scikit-Learn `MLPRegressor` + `StandardScaler` inside a `Pipeline`
- **Deployment Framework:** Streamlit + Joblib

---

## 1. High-Level System Architecture

The system follows a clean two-stage ML architecture separating **Offline Model Development & Persistence** from **Online Streamlit Inference**:

```text
+-----------------------------------------------------------------------+
|                    STAGE 1: OFFLINE ML PIPELINE                       |
|                                                                       |
|  [src/data_generator.py]                                              |
|    Generates ~700 synthetic EV trips (seed=42)                        |
|          |                                                            |
|          v                                                            |
|  [data/ev_trips_synthetic.csv]                                        |
|          |                                                            |
|          v                                                            |
|  [src/train.py] & [notebooks/01_ev_range_training_and_eda.ipynb]      |
|    1. 80/20 Train/Test Split (random_state=42)                        |
|    2. Fit StandardScaler ONLY on X_train                              |
|    3. Train MLPRegressor on scaled X_train                            |
|    4. Evaluate Test MAE (km) on X_test                                |
|          |                                                            |
|          v                                                            |
|  [models/ev_range_mlp_pipeline.joblib] + [models/model_metadata.json] |
+-----------------------------------------------------------------------+
                                   |
                        Saved Artifact (Joblib)
                                   |
                                   v
+-----------------------------------------------------------------------+
|                STAGE 2: ONLINE STREAMLIT APPLICATION                  |
|                                                                       |
|  [app.py]  <--->  [src/predict.py]                                    |
|    1. Load cached Pipeline via @st.cache_resource + joblib.load()     |
|    2. Read UI inputs:                                                 |
|         - 4 st.slider widgets (Battery, Speed, Load, Temperature)     |
|         - 1 st.checkbox widget (AC ON/OFF -> 1/0)                     |
|    3. Single-Point Prediction:                                        |
|         1-row DataFrame -> Pipeline.predict() -> Range (km)           |
|    4. What-If Speed Curve (20 to 100 km/h):                           |
|         81-row DataFrame (fixed inputs + speed 20..100)               |
|         -> Pipeline.predict() -> st.line_chart()                      |
+-----------------------------------------------------------------------+
```

---

## 2. Complete ML Workflow

1. **Configuration & Schema Contract (`src/config.py`):**
   - Single source of truth for `FEATURE_COLUMNS`, `TARGET_COLUMN`, `RANDOM_SEED = 42`, and input domain bounds.
   - Ensures training, notebook evaluation, automated tests, and Streamlit inference always use identical feature names and ordering:
     `['battery_capacity_kwh', 'avg_speed_kmh', 'vehicle_load_kg', 'outside_temp_c', 'ac_usage']`.

2. **Synthetic Data Generation (`src/data_generator.py` -> `data/ev_trips_synthetic.csv`):**
   - Deterministically generates `700` trips modeling non-linear EV consumption physics (rolling resistance, quadratic aerodynamic drag, low-speed auxiliary overhead, ambient temperature efficiency loss, and AC power draw).
   - Writes CSV to `data/ev_trips_synthetic.csv` without index columns.

3. **Leakage-Free Preprocessing & Training (`src/train.py` & `notebooks/01_ev_range_training_and_eda.ipynb`):**
   - Splits data into `X_train, X_test, y_train, y_test` (`80/20`, `random_state=42`).
   - Wraps `StandardScaler()` and `MLPRegressor(...)` in a `sklearn.pipeline.Pipeline`.
   - Calls `pipeline.fit(X_train, y_train)`, which strictly computes feature means and variances from `X_train` only.
   - Evaluates predictions on `X_test` using **Mean Absolute Error (MAE) in kilometres** as the primary metric, supported by residual diagnostics in the Jupyter Notebook.

4. **Model & Scaler Persistence (`models/`):**
   - Serializes the entire fitted `Pipeline` (containing both the fitted `StandardScaler` and trained `MLPRegressor`) to `models/ev_range_mlp_pipeline.joblib` using `joblib.dump`.
   - Writes `models/model_metadata.json` containing training metadata (feature order, dataset row count, train/test split sizes, train/test MAE in km, random seed, and model hyperparameters) for traceability in the UI and documentation.
   - **Why bundle scaler + model in a Pipeline?** Saving them together as a single Scikit-Learn `Pipeline` guarantees that inference can never accidentally skip scaling, apply mismatched column order, or use stale scaler parameters.

5. **Inference Layer (`src/predict.py`) & Streamlit Communication (`app.py`):**
   - `app.py` loads the `Pipeline` once per server session using `@st.cache_resource`.
   - User interactions with `st.slider` and `st.checkbox` update Python state automatically on Streamlit rerun.
   - `src/predict.py` validates/formats inputs into a `pandas.DataFrame` with `FEATURE_COLUMNS`, invokes `pipeline.predict(df)`, and returns predictions in `km` (clamped safely to `>= 0.0` if needed, though well-trained predictions will naturally remain positive within domain bounds).

---

## 3. What-If Speed Chart Architecture

The What-If speed chart lets customers visualize how cruising speed impacts EV range while all other trip parameters stay constant:

1. **Fixed State Capture:** Read current values of `battery_capacity_kwh`, `vehicle_load_kg`, `outside_temp_c`, and `ac_usage` (`0` or `1`).
2. **Speed Grid Construction:** Generate an integer sequence `speeds = list(range(20, 101, 1))` (`20 km/h` through `100 km/h`, 81 points).
3. **Batch Feature Matrix:** Construct an `81 x 5` `DataFrame` where the 4 fixed features are broadcast across all 81 rows and `avg_speed_kmh` varies from `20` to `100`.
4. **Vectorized Inference:** Execute a single `pipeline.predict(sweep_df)` call.
5. **Chart Rendering:** Build a `DataFrame` indexed by `Average Speed (km/h)` with column `Predicted Range (km)` and render it with `st.line_chart()`.
6. **Expected Visual Behavior:** Because `MLPRegressor` learns the underlying non-linear consumption curve, the chart displays realistic range behavior—peaking around moderate cruising speeds (~45–60 km/h) and declining toward `100 km/h` due to aerodynamic drag, with an overall downward shift when AC is ON, vehicle load increases, or temperature moves away from mild conditions.

---

## 4. Why `MLPRegressor` Is Appropriate Here

- **Non-linear Relationship Modeling:** EV range is governed by interacting non-linear effects—quadratic aerodynamic drag ($v^2$), inverse-speed auxiliary overhead ($1/v$), U-shaped ambient temperature effects, and speed-dependent AC energy cost per kilometre. Linear regression cannot capture this curvature without manual feature engineering, whereas a multi-layer perceptron with ReLU activations learns smooth non-linear mappings directly from the 5 scaled features.
- **Continuous Regression Target:** `range_km` is a continuous scalar output, matching `MLPRegressor` directly.
- **Appropriate Dataset Scale:** With ~700 trips and 5 dense numerical/binary features, a compact regularized MLP (e.g., `(64, 32)` hidden units) trains in seconds on CPU, generalizes cleanly when paired with `StandardScaler`, and illustrates neural network concepts (feature scaling sensitivity, hidden layers, activations, convergence, and overfitting checks) central to Module IX.

---

## 5. Technology Stack & Component Responsibilities

| Technology | Role in Project |
|---|---|
| **Python** | Core implementation language across data generation, training, tests, and Streamlit UI. |
| **NumPy** | Deterministic random sampling (`Generator`), vectorized synthetic physics equations, and speed sweep arrays. |
| **Pandas** | Structured tabular data handling (`DataFrame`), CSV serialization, and named-column inference inputs. |
| **Scikit-Learn** | `train_test_split`, `StandardScaler`, `Pipeline`, `MLPRegressor`, and `mean_absolute_error` (plus diagnostic metrics). |
| **Joblib** | Fast, reliable binary serialization and loading of the fitted `Pipeline` (`StandardScaler` + `MLPRegressor`). |
| **Matplotlib / Seaborn** | Exploratory data analysis, training loss/residual diagnostics, and error analysis visualizations inside the Jupyter Notebook. |
| **Jupyter Notebook** | Interactive deliverable (`notebooks/01_ev_range_training_and_eda.ipynb`) documenting synthetic assumptions, EDA, training, Test MAE, and error analysis. |
| **Streamlit** | Customer-facing dealer web app (`app.py`) with `st.slider`, `st.checkbox`, range metric display, `st.line_chart()`, and real-world range caveats. |

---

## 6. Module Interface Summary

- `src/config.py`: Exports constants (`FEATURE_COLUMNS`, `TARGET_COLUMN`, `RANDOM_SEED`, `FEATURE_BOUNDS`, `PATHS`).
- `src/data_generator.py`: Exports `generate_synthetic_trips(n_samples=700, seed=42) -> pd.DataFrame` and CLI entry point to write `data/ev_trips_synthetic.csv`.
- `src/train.py`: Exports `train_and_evaluate(...)` returning trained `Pipeline` and evaluation metrics (`train_mae_km`, `test_mae_km`, etc.), and persists artifacts to `models/`.
- `src/predict.py`: Exports `load_model_pipeline(model_path)`, `predict_single_range(pipeline, ...)`, and `predict_speed_curve(pipeline, ..., min_speed=20, max_speed=100, step=1)`.
- `app.py`: Thin Streamlit UI layer delegating all model loading and prediction formatting to `src/predict.py`.
