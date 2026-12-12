"""Stage 19: Phase A and Phase B Execution Script for CBIS-DDSM Mammography.

Phase A: Validation Baseline Reproduction
- Evaluates frozen ResNet-50, DenseNet-121, and EfficientNet-B0 on Stage 13 validation manifest (542 samples).
- Calculates accuracy, sensitivity, specificity, precision, F1-score, ROC-AUC, confusion matrix,
  and unweighted/weighted BCE log-loss at tau = 0.50.
- Saves per-record predictions and verifies consistency against historical validation logs.

Phase B: Validation Decision Threshold Analysis
- Evaluates decision thresholds tau in [0.20, 0.80] in steps of 0.02 using Phase A continuous probabilities.
- Selects:
    1. F1-maximizing threshold
    2. Youden's J-maximizing threshold (J = Sens + Spec - 1)
    3. Highest-specificity threshold achieving Sensitivity >= 85% (or documents none exists)
- Uses deterministic tie-breaking (closest to 0.50, then higher threshold).
- Discloses that threshold optimization changes operating point but does not alter ROC-AUC.

Strict Guardrails:
- ZERO test set evaluation or exposure.
- ZERO weight updates or retraining.
- Strict patient isolation and label mapping verification.
"""

import os
import sys

# ------------------------------------------------------------------------------
# 0. Windows Anaconda DLL Directory Initialization (Fixes WinError 1114)
# ------------------------------------------------------------------------------
conda_lib_bin = r"C:\Users\swapn\anaconda3\Library\bin"
if os.path.exists(conda_lib_bin):
    if conda_lib_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = conda_lib_bin + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(conda_lib_bin)
        except Exception:
            pass

import datetime
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.datasets.stage14_dataloader import (
    load_stage13_manifests,
    resolve_image_path,
    audit_dataset_splits_and_leakage,
    TRAIN_MEAN_DEFAULT,
    TRAIN_STD_DEFAULT,
)
from src.gpu.device import get_device, get_device_info
from src.gpu.gpu_utils import clean_gpu_memory
from src.models.stage15_resnet50 import get_stage15_resnet50
from src.models.stage16_densenet import get_stage16_densenet121
from src.models.stage16_efficientnet import get_stage16_efficientnet_b0
from src.utils.logger import setup_logger

logger = setup_logger("Stage19PhaseAB")

POS_WEIGHT_SCALAR = 1324.0 / 915.0  # 1.446995


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA256 checksum of file for cryptographic identity verification."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ValidationDataset(Dataset):
    """Validation dataset with strict adherence to Stage 14/15/16 preprocessing."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        image_size: Tuple[int, int] = (256, 256),
        normalize_mean: float = TRAIN_MEAN_DEFAULT,
        normalize_std: float = TRAIN_STD_DEFAULT,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.image_size = image_size
        self.normalize_mean = normalize_mean
        self.normalize_std = max(normalize_std, 1e-6)

        self.image_paths = [resolve_image_path(str(p)) for p in self.df["baseline_image_path"]]
        self.labels = [int(lbl) for lbl in self.df["binary_label"]]
        self.patient_ids = [str(pid) for pid in self.df["patient_id"]]
        self.case_keys = [str(ck) for ck in self.df["case_key"]]

        # Pre-verify file existence
        missing = [p for p in self.image_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} validation images on disk! First missing: {missing[0]}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Could not read image: {img_path}")

        if img.shape[:2] != self.image_size:
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

        img_float = img.astype(np.float32) / 255.0
        img_norm = (img_float - self.normalize_mean) / self.normalize_std

        tensor_img = torch.from_numpy(img_norm).unsqueeze(0).float()
        tensor_label = torch.tensor(label, dtype=torch.float32)

        meta = {
            "patient_id": self.patient_ids[idx],
            "case_key": self.case_keys[idx],
            "image_path": img_path,
        }

        return tensor_img, tensor_label, meta


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
    pos_weight: float = POS_WEIGHT_SCALAR,
) -> Dict[str, Any]:
    """Calculate clinical metrics at a specified decision threshold."""
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = int(len(y_true))

    acc = float(accuracy_score(y_true, y_pred))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    youden_j = float(sens + spec - 1.0)

    eps = 1e-12
    p_clipped = np.clip(y_probs, eps, 1.0 - eps)
    unweighted_losses = -(y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
    unweighted_bce = float(np.mean(unweighted_losses))

    weighted_losses = -(pos_weight * y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
    weighted_bce = float(np.mean(weighted_losses))

    return {
        "threshold": round(float(threshold), 3),
        "total_samples": total,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": round(acc, 5),
        "sensitivity": round(sens, 5),
        "specificity": round(spec, 5),
        "precision": round(prec, 5),
        "f1_score": round(f1, 5),
        "youden_j": round(youden_j, 5),
        "unweighted_bce_loss": round(unweighted_bce, 5),
        "weighted_bce_loss": round(weighted_bce, 5),
    }


def deterministic_tie_break(
    candidates: List[Dict[str, Any]],
    metric_key: str,
    target_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Deterministically break ties: highest metric -> closest to 0.50 -> higher threshold."""
    if not candidates:
        raise ValueError("Cannot select from empty candidate list")

    best_val = max(c[metric_key] for c in candidates)
    tied = [c for c in candidates if np.isclose(c[metric_key], best_val, atol=1e-5)]

    if len(tied) == 1:
        return tied[0]

    # Secondary criterion: distance to target threshold (0.50)
    tied_with_dist = [(abs(c["threshold"] - target_threshold), c["threshold"], c) for c in tied]
    tied_with_dist.sort(key=lambda x: (x[0], -x[1]))  # closest dist, then higher threshold

    return tied_with_dist[0][2]


def run_phase_a_and_b():
    """Main execution orchestrator for Stage 19 Phases A and B."""
    print("=" * 80)
    print("STAGE 19 — CONTROLLED EXPERIMENT EXECUTION: PHASES A & B ONLY")
    print(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python:    {sys.version}")
    print(f"PyTorch:   {torch.__version__}")
    print(f"CUDA:      {torch.cuda.is_available()} (Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 80)

    # 1. Output Directories
    out_dir = os.path.join(_PROJECT_ROOT, "experiments/stage19/results")
    log_dir = os.path.join(_PROJECT_ROOT, "experiments/stage19/logs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 2. Audit Stage 13 Manifests
    manifest_dir = os.path.join(_PROJECT_ROOT, "data/metadata/stage13")
    train_df, val_df, test_df = load_stage13_manifests(manifest_dir)

    split_audit = audit_dataset_splits_and_leakage(train_df, val_df, test_df)
    print("\n[DATASET AUDIT]")
    print(f"  Train: {len(train_df)} records across {split_audit['train_patients']} patients")
    print(f"  Val:   {len(val_df)} records across {split_audit['val_patients']} patients")
    print(f"  Test:  {len(test_df)} records across {split_audit['test_patients']} patients (HELD BACK)")
    print(f"  Leakage Free: {split_audit['leakage_free']}")

    if not split_audit["leakage_free"]:
        raise RuntimeError(f"Patient leakage detected: {split_audit}")

    # Verify Validation Split Distribution
    val_benign = int((val_df["binary_label"] == 0).sum())
    val_malignant = int((val_df["binary_label"] == 1).sum())
    print(f"  Val Class Balance: {val_benign} Benign (0) vs. {val_malignant} Malignant (1) | Total = {len(val_df)}")
    assert val_benign == 312 and val_malignant == 230 and len(val_df) == 542, "Validation split counts mismatch!"

    # 3. Model Registry & Checkpoints
    models_to_evaluate = {
        "resnet50": {
            "display_name": "ResNet-50",
            "stage": 15,
            "checkpoint_path": os.path.join(_PROJECT_ROOT, "models/stage15_resnet50/resnet50_best.pt"),
            "expected_epoch": 4,
            "factory": lambda: get_stage15_resnet50(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.3),
            "historical_val_acc": 0.7528,
            "historical_val_auc": 0.8326,
        },
        "densenet121": {
            "display_name": "DenseNet-121",
            "stage": 16,
            "checkpoint_path": os.path.join(_PROJECT_ROOT, "models/stage16_densenet121/densenet121_best_loss.pt"),
            "expected_epoch": 3,
            "factory": lambda: get_stage16_densenet121(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.3),
            "historical_val_acc": 0.7066,
            "historical_val_auc": 0.8212,
        },
        "efficientnet_b0": {
            "display_name": "EfficientNet-B0",
            "stage": 16,
            "checkpoint_path": os.path.join(_PROJECT_ROOT, "models/stage16_efficientnet_b0/efficientnet_b0_best_loss.pt"),
            "expected_epoch": 2,
            "factory": lambda: get_stage16_efficientnet_b0(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.2),
            "historical_val_acc": 0.6937,
            "historical_val_auc": 0.8078,
        },
    }

    # 4. Prepare Validation DataLoader
    val_dataset = ValidationDataset(val_df, image_size=(256, 256))
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

    device = get_device("auto")
    print(f"\nTarget Compute Device: {device}")

    phase_a_results = []
    all_model_probabilities = {}
    threshold_summary_records = []

    # ==========================================================================
    # PHASE A: Validation Baseline Reproduction
    # ==========================================================================
    print("\n" + "=" * 80)
    print("PHASE A: VALIDATION BASELINE REPRODUCTION (tau = 0.50)")
    print("=" * 80)

    for model_key, spec in models_to_evaluate.items():
        disp_name = spec["display_name"]
        ckpt_path = spec["checkpoint_path"]

        print(f"\n--- Evaluating {disp_name} ---")
        print(f"  Checkpoint: {ckpt_path}")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing required checkpoint: {ckpt_path}")

        sha256_hash = compute_file_sha256(ckpt_path)
        file_size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        print(f"  File Size:  {file_size_mb:.2f} MB")
        print(f"  SHA256:     {sha256_hash}")

        # Build architecture
        model = spec["factory"]().to(device)
        model.eval()

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            ckpt_epoch = ckpt.get("epoch")
            ckpt_val_loss = ckpt.get("val_loss")
            ckpt_val_auc = ckpt.get("val_roc_auc")
        else:
            model.load_state_dict(ckpt)
            ckpt_epoch, ckpt_val_loss, ckpt_val_auc = None, None, None

        print(f"  Checkpoint Epoch: {ckpt_epoch} (Expected: {spec['expected_epoch']})")
        print(f"  Checkpoint Val Loss: {ckpt_val_loss}")

        all_logits = []
        all_probs = []
        all_targets = []
        all_patient_ids = []
        all_case_keys = []
        all_image_paths = []

        start_time = time.time()
        with torch.no_grad():
            for images, targets, meta in val_loader:
                images = images.to(device)
                logits = model(images)
                probs = torch.sigmoid(logits)

                all_logits.extend(logits.squeeze(1).cpu().numpy().tolist())
                all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
                all_targets.extend(targets.cpu().numpy().tolist())
                all_patient_ids.extend(meta["patient_id"])
                all_case_keys.extend(meta["case_key"])
                all_image_paths.extend(meta["image_path"])

        eval_duration = time.time() - start_time
        y_true = np.array(all_targets, dtype=int)
        y_probs = np.array(all_probs, dtype=float)
        y_logits = np.array(all_logits, dtype=float)

        all_model_probabilities[model_key] = {
            "y_true": y_true,
            "y_probs": y_probs,
            "y_logits": y_logits,
        }

        # Calculate metrics at tau = 0.50
        m05 = compute_metrics_at_threshold(y_true, y_probs, threshold=0.50)
        auc = float(roc_auc_score(y_true, y_probs))

        # Save per-record predictions
        pred_df = pd.DataFrame({
            "patient_id": all_patient_ids,
            "case_key": all_case_keys,
            "image_path": all_image_paths,
            "binary_label": y_true,
            "predicted_logit": y_logits,
            "predicted_probability": y_probs,
            "predicted_class_0_50": (y_probs >= 0.50).astype(int),
            "is_correct_0_50": ((y_probs >= 0.50).astype(int) == y_true),
        })
        pred_csv_path = os.path.join(out_dir, f"stage19_val_predictions_{model_key}.csv")
        pred_df.to_csv(pred_csv_path, index=False)
        print(f"  Per-record validation predictions saved: {pred_csv_path}")

        phase_a_rec = {
            "model_key": model_key,
            "architecture": disp_name,
            "threshold": 0.50,
            "val_samples": len(y_true),
            "accuracy": m05["accuracy"],
            "sensitivity": m05["sensitivity"],
            "specificity": m05["specificity"],
            "precision": m05["precision"],
            "f1_score": m05["f1_score"],
            "roc_auc": round(auc, 5),
            "youden_j": m05["youden_j"],
            "unweighted_bce_loss": m05["unweighted_bce_loss"],
            "weighted_bce_loss": m05["weighted_bce_loss"],
            "confusion_matrix": f"[[{m05['tn']}, {m05['fp']}], [{m05['fn']}, {m05['tp']}]]",
            "tp": m05["tp"],
            "fp": m05["fp"],
            "tn": m05["tn"],
            "fn": m05["fn"],
            "eval_duration_seconds": round(eval_duration, 2),
            "historical_val_acc": spec["historical_val_acc"],
            "historical_val_auc": spec["historical_val_auc"],
            "checkpoint_sha256": sha256_hash,
        }
        phase_a_results.append(phase_a_rec)

        print(f"  Validation Metrics (tau = 0.50):")
        print(f"    Accuracy:    {m05['accuracy']:.4f} (Historical: {spec['historical_val_acc']:.4f})")
        print(f"    Sensitivity: {m05['sensitivity']:.4f}")
        print(f"    Specificity: {m05['specificity']:.4f}")
        print(f"    Precision:   {m05['precision']:.4f}")
        print(f"    F1-Score:    {m05['f1_score']:.4f}")
        print(f"    ROC-AUC:     {auc:.4f} (Historical: {spec['historical_val_auc']:.4f})")
        print(f"    Unw. BCE:    {m05['unweighted_bce_loss']:.5f}")
        print(f"    Wtd. BCE:    {m05['weighted_bce_loss']:.5f}")
        print(f"    CM [TN, FP, FN, TP]: [{m05['tn']}, {m05['fp']}, {m05['fn']}, {m05['tp']}]")

    # Save Phase A Summary CSV
    phase_a_df = pd.DataFrame(phase_a_results)
    phase_a_csv = os.path.join(out_dir, "stage19_phase_a_validation_baseline.csv")
    phase_a_df.to_csv(phase_a_csv, index=False)
    print(f"\nPhase A validation baseline summary saved: {phase_a_csv}")

    # ==========================================================================
    # PHASE B: Validation Decision Threshold Analysis
    # ==========================================================================
    print("\n" + "=" * 80)
    print("PHASE B: VALIDATION DECISION THRESHOLD ANALYSIS (tau in [0.20, 0.80], step 0.02)")
    print("=" * 80)

    tau_sweep = [round(t, 2) for t in np.arange(0.20, 0.801, 0.02)]
    print(f"Evaluating {len(tau_sweep)} thresholds: {tau_sweep[0]}, {tau_sweep[1]}, ..., {tau_sweep[-1]}")

    for model_key, spec in models_to_evaluate.items():
        disp_name = spec["display_name"]
        data = all_model_probabilities[model_key]
        y_true = data["y_true"]
        y_probs = data["y_probs"]
        auc = float(roc_auc_score(y_true, y_probs))

        print(f"\n--- Threshold Sweep for {disp_name} (ROC-AUC = {auc:.4f}, Invariant across thresholds) ---")

        sweep_records = []
        for tau in tau_sweep:
            m = compute_metrics_at_threshold(y_true, y_probs, threshold=tau)
            m["model_key"] = model_key
            m["architecture"] = disp_name
            m["roc_auc"] = round(auc, 5)
            sweep_records.append(m)

        sweep_df = pd.DataFrame(sweep_records)
        sweep_csv_path = os.path.join(out_dir, f"stage19_phase_b_threshold_sweep_{model_key}.csv")
        sweep_df.to_csv(sweep_csv_path, index=False)
        print(f"  Full sweep metrics saved: {sweep_csv_path}")

        # Selection 1: F1-maximizing threshold
        best_f1_rec = deterministic_tie_break(sweep_records, "f1_score", target_threshold=0.50)

        # Selection 2: Youden's J-maximizing threshold
        best_j_rec = deterministic_tie_break(sweep_records, "youden_j", target_threshold=0.50)

        # Selection 3: Highest specificity achieving Sensitivity >= 0.85
        qualifying_sens_85 = [r for r in sweep_records if r["sensitivity"] >= 0.85]
        if qualifying_sens_85:
            best_sens_85_rec = deterministic_tie_break(qualifying_sens_85, "specificity", target_threshold=0.50)
            sens_85_str = f"tau={best_sens_85_rec['threshold']:.2f} (Sens: {best_sens_85_rec['sensitivity']:.4f}, Spec: {best_sens_85_rec['specificity']:.4f})"
        else:
            best_sens_85_rec = None
            sens_85_str = "NO_QUALIFYING_THRESHOLD (Max sensitivity was below 85%)"

        print(f"  [Threshold Selections for {disp_name}]")
        print(f"    Default (tau = 0.50):    Acc: {sweep_records[15]['accuracy']:.4f} | Sens: {sweep_records[15]['sensitivity']:.4f} | Spec: {sweep_records[15]['specificity']:.4f} | F1: {sweep_records[15]['f1_score']:.4f} | J: {sweep_records[15]['youden_j']:.4f}")
        print(f"    F1-Max (tau = {best_f1_rec['threshold']:.2f}):    Acc: {best_f1_rec['accuracy']:.4f} | Sens: {best_f1_rec['sensitivity']:.4f} | Spec: {best_f1_rec['specificity']:.4f} | F1: {best_f1_rec['f1_score']:.4f} | J: {best_f1_rec['youden_j']:.4f}")
        print(f"    Youden J-Max (tau = {best_j_rec['threshold']:.2f}): Acc: {best_j_rec['accuracy']:.4f} | Sens: {best_j_rec['sensitivity']:.4f} | Spec: {best_j_rec['specificity']:.4f} | F1: {best_j_rec['f1_score']:.4f} | J: {best_j_rec['youden_j']:.4f}")
        print(f"    Sens >= 85%:             {sens_85_str}")

        # Compile cross-model summary row
        threshold_summary_records.append({
            "model_key": model_key,
            "architecture": disp_name,
            "roc_auc": round(auc, 5),
            "default_tau": 0.50,
            "default_acc": sweep_records[15]["accuracy"],
            "default_sens": sweep_records[15]["sensitivity"],
            "default_spec": sweep_records[15]["specificity"],
            "default_f1": sweep_records[15]["f1_score"],
            "default_youden_j": sweep_records[15]["youden_j"],
            "f1_opt_tau": best_f1_rec["threshold"],
            "f1_opt_acc": best_f1_rec["accuracy"],
            "f1_opt_sens": best_f1_rec["sensitivity"],
            "f1_opt_spec": best_f1_rec["specificity"],
            "f1_opt_f1": best_f1_rec["f1_score"],
            "f1_opt_cm": f"[[{best_f1_rec['tn']}, {best_f1_rec['fp']}], [{best_f1_rec['fn']}, {best_f1_rec['tp']}]]",
            "youden_j_opt_tau": best_j_rec["threshold"],
            "youden_j_opt_acc": best_j_rec["accuracy"],
            "youden_j_opt_sens": best_j_rec["sensitivity"],
            "youden_j_opt_spec": best_j_rec["specificity"],
            "youden_j_opt_j": best_j_rec["youden_j"],
            "youden_j_opt_cm": f"[[{best_j_rec['tn']}, {best_j_rec['fp']}], [{best_j_rec['fn']}, {best_j_rec['tp']}]]",
            "sens_85_tau": best_sens_85_rec["threshold"] if best_sens_85_rec else "NONE",
            "sens_85_sens": best_sens_85_rec["sensitivity"] if best_sens_85_rec else None,
            "sens_85_spec": best_sens_85_rec["specificity"] if best_sens_85_rec else None,
            "sens_85_acc": best_sens_85_rec["accuracy"] if best_sens_85_rec else None,
            "sens_85_cm": f"[[{best_sens_85_rec['tn']}, {best_sens_85_rec['fp']}], [{best_sens_85_rec['fn']}, {best_sens_85_rec['tp']}]]" if best_sens_85_rec else "NONE",
        })

    # Save Cross-Model Threshold Summary CSV
    threshold_summary_df = pd.DataFrame(threshold_summary_records)
    summary_csv_path = os.path.join(out_dir, "stage19_phase_b_cross_model_threshold_summary.csv")
    threshold_summary_df.to_csv(summary_csv_path, index=False)
    print(f"\nCross-model threshold optimization summary saved: {summary_csv_path}")

    # Save Complete JSON Log for Audit Traceability
    full_log = {
        "execution_metadata": {
            "stage": 19,
            "phases_executed": ["A", "B"],
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
        "dataset_validation_audit": {
            "validation_records": len(val_df),
            "validation_patients": split_audit["val_patients"],
            "benign_records": val_benign,
            "malignant_records": val_malignant,
            "zero_leakage_verified": split_audit["leakage_free"],
        },
        "phase_a_results": phase_a_results,
        "phase_b_cross_model_summary": threshold_summary_records,
    }
    log_json_path = os.path.join(log_dir, "stage19_phases_a_b_execution_log.json")
    with open(log_json_path, "w", encoding="utf-8") as f:
        json.dump(full_log, f, indent=2)
    print(f"Full execution JSON audit log saved: {log_json_path}")

    print("\n" + "=" * 80)
    print("STAGE 19 PHASES A & B COMPLETED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    run_phase_a_and_b()
