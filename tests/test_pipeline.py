"""Test B & Test E: Saved model pipeline inspection, leakage check, and reload verification."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATASET_PATH, FEATURE_COLUMNS, MODEL_PIPELINE_PATH
from src.train import split_dataset


def test_saved_pipeline_structure_and_feature_order() -> None:
    """Saved artifact must exist and contain StandardScaler -> MLPRegressor with exact features."""
    assert MODEL_PIPELINE_PATH.exists(), f"Missing trained pipeline at {MODEL_PIPELINE_PATH}"
    pipeline = joblib.load(MODEL_PIPELINE_PATH)

    assert isinstance(pipeline, Pipeline)
    assert "scaler" in pipeline.named_steps
    assert "regressor" in pipeline.named_steps
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert isinstance(pipeline.named_steps["regressor"], MLPRegressor)
    assert list(pipeline.feature_names_in_) == FEATURE_COLUMNS


def test_scaler_fitted_only_on_training_split_and_valid_predictions() -> None:
    """Verify StandardScaler statistics match X_train (no leakage) and outputs are positive."""
    df = pd.read_csv(DATASET_PATH)
    X_train, X_test, _, _ = split_dataset(df)

    pipeline = joblib.load(MODEL_PIPELINE_PATH)
    scaler: StandardScaler = pipeline.named_steps["scaler"]

    assert np.allclose(scaler.mean_, X_train.mean().to_numpy(), atol=1e-9)
    assert not np.allclose(scaler.mean_, df[FEATURE_COLUMNS].mean().to_numpy(), atol=1e-4)

    preds = pipeline.predict(X_test)
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0.0)


def test_model_reload_round_trip_consistency(tmp_path: Path) -> None:
    """Reloading the saved pipeline must produce identical predictions within numerical tolerance."""
    df = pd.read_csv(DATASET_PATH)
    _, X_test, _, _ = split_dataset(df)
    sample_batch = X_test.iloc[:10]

    original_pipeline = joblib.load(MODEL_PIPELINE_PATH)
    original_preds = original_pipeline.predict(sample_batch)

    # Reload directly from existing artifact and also verify a temporary copy round-trip
    reloaded_existing = joblib.load(MODEL_PIPELINE_PATH)
    reloaded_existing_preds = reloaded_existing.predict(sample_batch)
    assert np.allclose(original_preds, reloaded_existing_preds, atol=1e-9)

    temp_copy_path = tmp_path / "ev_range_pipeline_copy.joblib"
    joblib.dump(original_pipeline, temp_copy_path)
    reloaded_copy = joblib.load(temp_copy_path)
    reloaded_copy_preds = reloaded_copy.predict(sample_batch)
    assert np.allclose(original_preds, reloaded_copy_preds, atol=1e-9)
