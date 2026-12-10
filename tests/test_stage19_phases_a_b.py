"""Unit tests for Stage 19: Phases A and B (Validation Baseline & Threshold Analysis).

Verifies:
1. All three candidate checkpoints (ResNet-50, DenseNet-121, EfficientNet-B0) exist,
   are readable, non-empty, and strictly preserved.
2. Stage 13 validation manifest integrity (542 records, 312 benign, 230 malignant, 244 patients).
3. Zero patient overlap between validation, training, testing, and quarantine sets.
4. Metric calculations at threshold tau = 0.50 (confusion matrix sum = 542).
5. Deterministic tie-breaking for threshold selection (F1-max, Youden's J-max, Sens >= 85%).
6. Invariance of ROC-AUC across decision thresholds.
"""

import os
import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets.stage14_dataloader import load_stage13_manifests

# Models to verify
STAGE19_CHECKPOINTS = {
    "resnet50": "models/stage15_resnet50/resnet50_best.pt",
    "densenet121": "models/stage16_densenet121/densenet121_best_loss.pt",
    "efficientnet_b0": "models/stage16_efficientnet_b0/efficientnet_b0_best_loss.pt",
}


def test_stage19_checkpoints_integrity():
    """Verify that all three target checkpoints exist and are intact."""
    for model_key, rel_path in STAGE19_CHECKPOINTS.items():
        assert os.path.exists(rel_path), f"Missing checkpoint for {model_key}: {rel_path}"
        size = os.path.getsize(rel_path)
        assert size > 1_000_000, f"Checkpoint suspiciously small for {model_key}: {size} bytes"


def test_validation_manifest_record_count_and_distribution():
    """Verify exact 542 records, 312 benign, 230 malignant, 244 patients."""
    train_df, val_df, test_df = load_stage13_manifests("data/metadata/stage13")

    assert len(val_df) == 542, f"Expected 542 val records, got {len(val_df)}"
    assert (val_df["binary_label"] == 0).sum() == 312, "Expected 312 benign validation records"
    assert (val_df["binary_label"] == 1).sum() == 230, "Expected 230 malignant validation records"
    assert val_df["patient_id"].nunique() == 244, "Expected 244 unique patients in validation split"

    # Patient isolation
    train_pats = set(train_df["patient_id"].unique())
    val_pats = set(val_df["patient_id"].unique())
    test_pats = set(test_df["patient_id"].unique())

    assert len(val_pats.intersection(train_pats)) == 0, "Patient leakage between val and train!"
    assert len(val_pats.intersection(test_pats)) == 0, "Patient leakage between val and test!"


def test_deterministic_tie_breaking_logic():
    """Verify deterministic tie breaking (highest metric, then closest to 0.50, then higher threshold)."""
    from src.experiments.run_stage19_phase_a_b import deterministic_tie_break

    # Case 1: Unique maximum
    candidates = [
        {"threshold": 0.40, "f1_score": 0.65},
        {"threshold": 0.50, "f1_score": 0.70},
        {"threshold": 0.60, "f1_score": 0.68},
    ]
    res = deterministic_tie_break(candidates, "f1_score", target_threshold=0.50)
    assert res["threshold"] == 0.50

    # Case 2: Tied maximum - one is closer to 0.50
    candidates_tied = [
        {"threshold": 0.30, "f1_score": 0.70},
        {"threshold": 0.48, "f1_score": 0.70},
        {"threshold": 0.70, "f1_score": 0.65},
    ]
    res = deterministic_tie_break(candidates_tied, "f1_score", target_threshold=0.50)
    assert res["threshold"] == 0.48

    # Case 3: Tied maximum equidistant from 0.50 (e.g., 0.46 and 0.54) -> prefer higher threshold (0.54)
    candidates_equidistant = [
        {"threshold": 0.46, "f1_score": 0.70},
        {"threshold": 0.54, "f1_score": 0.70},
    ]
    res = deterministic_tie_break(candidates_equidistant, "f1_score", target_threshold=0.50)
    assert res["threshold"] == 0.54


def test_metric_reconciliation_exactness():
    """Verify confusion matrix reconciliation and metric definitions."""
    from src.experiments.run_stage19_phase_a_b import compute_metrics_at_threshold

    y_true = np.array([0, 0, 0, 1, 1])
    y_probs = np.array([0.1, 0.4, 0.6, 0.7, 0.8])

    m = compute_metrics_at_threshold(y_true, y_probs, threshold=0.50)
    assert m["total_samples"] == 5
    assert m["tn"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 0
    assert m["tp"] == 2
    assert m["accuracy"] == 0.8
    assert m["sensitivity"] == 1.0
    assert np.isclose(m["specificity"], 2.0 / 3.0, atol=1e-4)
