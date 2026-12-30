# Implementation Plan — Electric Vehicle Range Estimator

- **Case Study:** 115 — Electric Vehicle Range Estimator with a What-If Speed Chart
- **Status:** Phase 0 Complete — Awaiting user approval to begin Phase 1.

---

## Phase Overview

| Phase | Goal | Key Deliverables Produced |
|---|---|---|
| **Phase 0** *(Current)* | Workspace inspection, design specification, system architecture, and phased plan | `design_spec.md`, `architecture.md`, `implementation_plan.md` |
| **Phase 1** | Project scaffolding & deterministic synthetic dataset generation + validation | `requirements.txt`, `src/config.py`, `src/data_generator.py`, `data/ev_trips_synthetic.csv` |
| **Phase 2** | Leakage-free `MLPRegressor` training, Test MAE evaluation, model persistence, & Jupyter Notebook error analysis | `src/train.py`, `models/ev_range_mlp_pipeline.joblib`, `models/model_metadata.json`, `notebooks/01_ev_range_training_and_eda.ipynb` |
| **Phase 3** | Shared inference module & Streamlit application with What-If speed chart and real-world range caveats | `src/predict.py`, `app.py` |
| **Phase 4** | Automated test suite, end-to-end verification, 3 speed screenshots, & final documentation | `tests/test_pipeline.py`, `screenshots/*.png`, `README.md` |

---

## Detailed Phase Breakdown

### Phase 1: Project Scaffolding & Synthetic Dataset Generation
1. Create the directory structure (`data/`, `notebooks/`, `models/`, `src/`, `screenshots/`, `tests/`).
2. Create `requirements.txt` with pinned/compatible versions of `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `jupyter`, and `pytest`.
3. Implement `src/config.py` defining exact column names, units, slider/feature bounds, random seed (`42`), and artifact paths.
4. Implement `src/data_generator.py` with documented physics-inspired assumptions and generate `data/ev_trips_synthetic.csv` (`700` rows).
5. Verify dataset schema, summary statistics, null checks, and directional physical sensibility.

### Phase 2: Model Training, Evaluation & Jupyter Notebook
1. Implement `src/train.py`:
   - Load `data/ev_trips_synthetic.csv`.
   - Perform `80/20` train/test split (`random_state=42`).
   - Fit `Pipeline([('scaler', StandardScaler()), ('regressor', MLPRegressor(...))])` strictly on `X_train`.
   - Compute and log Test MAE in kilometres (primary metric), alongside Train MAE, RMSE, and $R^2$.
   - Save `models/ev_range_mlp_pipeline.joblib` and `models/model_metadata.json`.
2. Create and execute `notebooks/01_ev_range_training_and_eda.ipynb`:
   - Document synthetic data assumptions clearly.
   - Perform EDA (distributions, feature correlations, speed vs. range non-linearity, AC impact).
   - Train/verify the `MLPRegressor` pipeline and report Test MAE in km.
   - Perform error analysis (predicted vs. actual plot, residual distribution, residual vs. speed/temperature/load/AC).
   - Include short explanation of why real-world range differs from the estimate.

### Phase 3: Inference Utility & Streamlit Web Application
1. Implement `src/predict.py` with:
   - Model loading helper (`joblib.load`).
   - Single-input DataFrame assembly and prediction (`predict_single_range`).
   - Speed curve sweep (`20` to `100 km/h`) returning a clean DataFrame for `st.line_chart()` (`predict_speed_curve`).
2. Implement `app.py`:
   - Page title, concise dealer-friendly intro, and clear synthetic-data notice.
   - 4 `st.slider` controls (battery capacity, average speed, vehicle load, outside temperature).
   - 1 `st.checkbox` control for air-conditioner usage (ON/OFF).
   - Prominent predicted range display in kilometres (`km`).
   - What-If Speed Chart (`20–100 km/h` fixed other inputs) rendered via `st.line_chart()`.
   - Short, clear explanation of why real-world range may differ from the estimate.

### Phase 4: Testing, Screenshots & Final Documentation
1. Create `tests/test_pipeline.py` covering:
   - Synthetic dataset schema, row count, bounds, and zero-null checks.
   - Data leakage check (verifying `StandardScaler` parameters match `X_train`).
   - Model artifact load & prediction reproducibility.
   - What-If speed curve shape/domain validation (`20–100 km/h`).
2. Run `pytest` and verify all tests pass.
3. Launch Streamlit locally and verify all controls and `st.line_chart()` interactively.
4. Capture 3 screenshots in `screenshots/` demonstrating predictions at three distinct speeds (e.g., `30 km/h`, `60 km/h`, `95 km/h`).
5. Write `README.md` with project overview, setup/run instructions, documented assumptions, Test MAE summary, and real-world range explanation.
6. Final consistency audit against every Mandatory Deliverable in Case Study 115.
