"""Training, evaluation, and persistence script for Case Study 115 (MLPRegressor).

Loads the validated synthetic EV trip dataset, performs an 80:20 train-test split,
builds a leakage-free Scikit-Learn Pipeline (StandardScaler + MLPRegressor),
evaluates training and testing MAE in kilometres, persists the fitted pipeline
with Joblib, and verifies round-trip reload consistency.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATASET_COLUMNS,
    DATASET_PATH,
    FEATURE_COLUMNS,
    MLP_PARAMS,
    MODEL_METADATA_PATH,
    MODEL_PIPELINE_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass(frozen=True)
class TrainingReport:
    """Summary of actual training, evaluation, and persistence verification."""

    total_records: int
    train_records: int
    test_records: int
    train_mae_km: float
    test_mae_km: float
    n_iter: int
    max_iter: int
    converged: bool
    final_loss: float
    model_path: str
    reload_max_abs_diff: float
    sample_actual_km: float
    sample_original_pred_km: float
    sample_reloaded_pred_km: float


def load_and_validate_training_data(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load CSV dataset and validate required schema before splitting."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    missing_cols = [col for col in DATASET_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    if list(df.columns) != DATASET_COLUMNS:
        df = df[DATASET_COLUMNS]

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")

    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate features/target and perform deterministic train-test split."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_pipeline(mlp_params: Dict[str, object] | None = None) -> Pipeline:
    """Construct the leakage-free StandardScaler + MLPRegressor pipeline."""
    params = dict(MLP_PARAMS if mlp_params is None else mlp_params)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", MLPRegressor(**params)),
        ]
    )


def save_pipeline_and_metadata(
    pipeline: Pipeline,
    report: TrainingReport,
    model_path: Path = MODEL_PIPELINE_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> None:
    """Persist fitted pipeline with Joblib and store evaluation metadata JSON."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "mlp_params": MLP_PARAMS,
        "metrics_and_verification": asdict(report),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PIPELINE_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> Tuple[Pipeline, TrainingReport]:
    """Execute full training, evaluation, persistence, and reload verification."""
    df = load_and_validate_training_data(dataset_path)
    X_train, X_test, y_train, y_test = split_dataset(df)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_mae = float(mean_absolute_error(y_train, y_train_pred))
    test_mae = float(mean_absolute_error(y_test, y_test_pred))

    mlp: MLPRegressor = pipeline.named_steps["regressor"]
    n_iter = int(mlp.n_iter_)
    max_iter = int(mlp.max_iter)
    converged = n_iter < max_iter
    final_loss = float(mlp.loss_)

    # Save first with preliminary report, verify reload, then finalize metadata
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    if not model_path.exists():
        raise IOError(f"Failed to save model pipeline to {model_path}")

    reloaded_pipeline: Pipeline = joblib.load(model_path)
    reloaded_test_pred = reloaded_pipeline.predict(X_test)
    max_abs_diff = float(np.max(np.abs(y_test_pred - reloaded_test_pred)))

    if not np.allclose(y_test_pred, reloaded_test_pred, atol=1e-9):
        raise AssertionError(
            f"Reloaded pipeline predictions differ from original (max diff={max_abs_diff})."
        )

    sample_row = X_test.iloc[[0]]
    sample_actual = float(y_test.iloc[0])
    sample_orig_pred = float(pipeline.predict(sample_row)[0])
    sample_reload_pred = float(reloaded_pipeline.predict(sample_row)[0])

    report = TrainingReport(
        total_records=len(df),
        train_records=len(X_train),
        test_records=len(X_test),
        train_mae_km=train_mae,
        test_mae_km=test_mae,
        n_iter=n_iter,
        max_iter=max_iter,
        converged=converged,
        final_loss=final_loss,
        model_path=str(model_path),
        reload_max_abs_diff=max_abs_diff,
        sample_actual_km=sample_actual,
        sample_original_pred_km=sample_orig_pred,
        sample_reloaded_pred_km=sample_reload_pred,
    )

    save_pipeline_and_metadata(
        pipeline=pipeline,
        report=report,
        model_path=model_path,
        metadata_path=metadata_path,
    )
    return pipeline, report


def print_training_report(pipeline: Pipeline, report: TrainingReport) -> None:
    """Print formatted model training, evaluation, and persistence summary."""
    mlp: MLPRegressor = pipeline.named_steps["regressor"]
    print("=" * 72)
    print("MLPREGRESSOR TRAINING & EVALUATION REPORT (CASE STUDY 115)")
    print("=" * 72)
    print(f"Total Records      : {report.total_records}")
    print(f"Training Records   : {report.train_records} (80%)")
    print(f"Testing Records    : {report.test_records} (20%)")
    print(f"Feature Columns    : {FEATURE_COLUMNS}")
    print(f"Target Column      : {TARGET_COLUMN} (km)")
    print("-" * 72)
    print("Model Configuration:")
    print(f"  Algorithm        : MLPRegressor (inside StandardScaler Pipeline)")
    print(f"  Hidden Layers    : {mlp.hidden_layer_sizes}")
    print(f"  Activation       : {mlp.activation}")
    print(f"  Solver           : {mlp.solver}")
    print(f"  Alpha (L2)       : {mlp.alpha}")
    print(f"  Early Stopping   : {mlp.early_stopping} (val_frac={mlp.validation_fraction})")
    print(f"  Random State     : {mlp.random_state}")
    print("-" * 72)
    print("Training & Evaluation Results:")
    print(f"  Iterations Run   : {report.n_iter} / {report.max_iter}")
    print(f"  Converged        : {report.converged}")
    print(f"  Final Train Loss : {report.final_loss:.4f}")
    print(f"  Training MAE     : {report.train_mae_km:.2f} km")
    print(f"  Test MAE         : {report.test_mae_km:.2f} km")
    print("-" * 72)
    print("Persistence & Reload Verification:")
    print(f"  Saved Pipeline   : {report.model_path}")
    print(f"  Sample Actual    : {report.sample_actual_km:.2f} km")
    print(f"  Original Predict : {report.sample_original_pred_km:.2f} km")
    print(f"  Reloaded Predict : {report.sample_reloaded_pred_km:.2f} km")
    print(f"  Max Abs Diff     : {report.reload_max_abs_diff:.2e} km")
    print("=" * 72)


def main() -> None:
    """CLI entry point for training and verifying the EV range model."""
    pipeline, report = train_and_evaluate()
    print_training_report(pipeline, report)


if __name__ == "__main__":
    main()
