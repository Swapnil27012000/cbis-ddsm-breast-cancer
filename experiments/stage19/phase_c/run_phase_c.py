"""Stage 19.2: Phase C Hyperparameter Search Runner for CBIS-DDSM Mammography.

Executes a controlled learning-rate and weight-decay search for DenseNet-121 and ResNet-50.
Features:
- Strict training set isolation (N=2,239) for gradient updates.
- Strict validation set isolation (N=542) for early stopping and model selection.
- Zero test set access (held back and blinded).
- Proper gradient accumulation loss scaling and trailing batch window flush.
- AMP for training; pure FP32 for validation evaluation.
- Isolated checkpoints and logs in experiments/stage19/phase_c/.
"""

import argparse
import datetime
import json
import logging
import os
import sys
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
import yaml

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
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
from src.gpu.gpu_utils import clean_gpu_memory, get_memory_stats
from src.models.stage15_resnet50 import Stage15ResNet50, get_stage15_resnet50
from src.models.stage16_densenet import Stage16DenseNet121, get_stage16_densenet121
from src.utils.logger import setup_logger

logger = setup_logger("Stage19PhaseC")

POS_WEIGHT_SCALAR = 1324.0 / 915.0  # 1.446995


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across libraries."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Stage19Dataset(Dataset):
    """PyTorch Dataset for Stage 19 Mammograms."""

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

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        p = self.image_paths[idx]
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Could not load image: {p}")

        if img.shape[:2] != self.image_size:
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

        img_float = img.astype(np.float32) / 255.0
        img_norm = (img_float - self.normalize_mean) / self.normalize_std
        tensor_img = torch.from_numpy(img_norm).unsqueeze(0).float()
        tensor_label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor_img, tensor_label, self.patient_ids[idx]


def evaluate_fp32(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
    """Strict full-precision FP32 validation evaluation."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device)
            targets = targets.to(device).unsqueeze(1)

            # Strict FP32 forward pass
            logits = model(images)
            loss = criterion(logits, targets)
            probs = torch.sigmoid(logits)

            bs = images.size(0)
            running_loss += loss.item() * bs
            total_samples += bs

            all_targets.extend(targets.squeeze(1).cpu().numpy().tolist())
            all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())

    epoch_loss = running_loss / max(total_samples, 1)
    y_true = np.array(all_targets, dtype=int)
    y_probs = np.array(all_probs, dtype=float)

    # Standard metrics at tau = 0.50
    y_pred = (y_probs >= 0.50).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    acc = float(accuracy_score(y_true, y_pred))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.5

    metrics = {
        "val_accuracy": round(acc, 5),
        "val_sensitivity": round(sens, 5),
        "val_specificity": round(spec, 5),
        "val_precision": round(prec, 5),
        "val_f1": round(f1, 5),
        "val_roc_auc": round(auc, 5),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confusion_matrix": f"[[{tn}, {fp}], [{fn}, {tp}]]",
    }
    return epoch_loss, metrics, y_true, y_probs


def run_single_experiment(
    run_cfg: Dict[str, Any],
    master_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Execute a single Phase C training and validation run."""
    run_id = run_cfg["run_id"]
    arch = run_cfg["model_architecture"]
    lr = float(run_cfg["learning_rate"])
    wd = float(run_cfg["weight_decay"])
    max_epochs = int(master_cfg["training_standards"]["max_epochs"])
    patience = int(master_cfg["training_standards"]["early_stopping_patience"])
    accum_steps = int(master_cfg["training_standards"]["accum_steps"])
    batch_size = int(master_cfg["training_standards"]["batch_size"])
    seed = int(master_cfg.get("seed", 42))

    set_seed(seed)
    clean_gpu_memory(0 if device.type == "cuda" else None)

    logger.info("=" * 80)
    logger.info(f"STARTING PHASE C RUN: {run_id}")
    logger.info(f"  Architecture: {arch} | LR: {lr:.2e} | WD: {wd:.2e} | Seed: {seed}")
    logger.info("=" * 80)

    # 1. Output directories
    ckpt_dir = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["checkpoints_dir"])
    log_dir = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["logs_dir"])
    res_dir = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["results_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    best_ckpt_path = os.path.join(ckpt_dir, f"{run_id}_best_loss.pt")
    final_ckpt_path = os.path.join(ckpt_dir, f"{run_id}_final.pt")
    history_csv_path = os.path.join(log_dir, f"{run_id}_history.csv")

    # 2. Manifests
    train_manifest_path = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["train_manifest"])
    val_manifest_path = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["val_manifest"])
    train_df = pd.read_csv(train_manifest_path)
    val_df = pd.read_csv(val_manifest_path)

    assert len(train_df) == 2239 and len(val_df) == 542, "Manifest row count mismatch!"

    train_ds = Stage19Dataset(train_df)
    val_ds = Stage19Dataset(val_df)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    # 3. Model instantiation
    if arch == "densenet121":
        model = get_stage16_densenet121(in_channels=1, num_classes=1, pretrained=True, dropout_rate=0.3).to(device)
    elif arch == "resnet50":
        model = get_stage15_resnet50(in_channels=1, num_classes=1, pretrained=True, dropout_rate=0.3).to(device)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    # 4. Optimizer, Scheduler, Loss, Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    pos_weight = torch.tensor([POS_WEIGHT_SCALAR], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics = {}
    patience_counter = 0
    history = []
    total_training_start = time.time()

    # 5. Training Loop
    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        model.train()
        running_train_loss = 0.0
        train_samples = 0
        optimizer.zero_grad()

        num_batches = len(train_loader)
        for batch_idx, (images, targets, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).unsqueeze(1)

            # AMP Forward
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
                # Scale loss by accumulation steps
                loss = loss / accum_steps

            scaler.scale(loss).backward()
            running_train_loss += loss.item() * accum_steps * images.size(0)
            train_samples += images.size(0)

            # Accumulation Step & Trailing Window Flush
            is_accum_boundary = ((batch_idx + 1) % accum_steps == 0)
            is_last_batch = (batch_idx + 1 == num_batches)

            if is_accum_boundary or is_last_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        train_loss = running_train_loss / max(train_samples, 1)

        # Strict FP32 Validation Evaluation
        val_loss, val_metrics, _, _ = evaluate_fp32(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_dur = time.time() - epoch_start

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": val_metrics["val_accuracy"],
            "val_sensitivity": val_metrics["val_sensitivity"],
            "val_specificity": val_metrics["val_specificity"],
            "val_precision": val_metrics["val_precision"],
            "val_f1": val_metrics["val_f1"],
            "val_roc_auc": val_metrics["val_roc_auc"],
            "epoch_duration_seconds": round(epoch_dur, 2),
            "lr": current_lr,
        }
        history.append(epoch_record)
        pd.DataFrame(history).to_csv(history_csv_path, index=False)

        logger.info(
            f"Epoch {epoch:02d}/{max_epochs:02d} [{epoch_dur:.1f}s] | "
            f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | "
            f"Val Acc: {val_metrics['val_accuracy']*100:.2f}% | "
            f"Val AUC: {val_metrics['val_roc_auc']:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # Primary Selection Criterion: Minimal val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_val_metrics = {**val_metrics, "val_loss": round(val_loss, 5)}
            patience_counter = 0

            torch.save({
                "run_id": run_id,
                "architecture": arch,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "selection_metric": "min_val_loss",
                "learning_rate": lr,
                "weight_decay": wd,
            }, best_ckpt_path)
            logger.info(f"  --> [NEW BEST CHECKPOINT] Saved epoch {epoch} (val_loss: {val_loss:.5f}) to {best_ckpt_path}")
        else:
            patience_counter += 1
            logger.info(f"  Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    # Save final model
    torch.save({
        "run_id": run_id,
        "architecture": arch,
        "epoch": len(history),
        "model_state_dict": model.state_dict(),
        "final_epoch_metrics": history[-1] if history else {},
    }, final_ckpt_path)

    total_duration = time.time() - total_training_start
    logger.info(f"Run {run_id} complete in {total_duration/60:.2f} mins. Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.5f})")

    summary = {
        "run_id": run_id,
        "architecture": arch,
        "learning_rate": lr,
        "weight_decay": wd,
        "total_epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_accuracy": best_val_metrics.get("val_accuracy"),
        "best_val_sensitivity": best_val_metrics.get("val_sensitivity"),
        "best_val_specificity": best_val_metrics.get("val_specificity"),
        "best_val_precision": best_val_metrics.get("val_precision"),
        "best_val_f1": best_val_metrics.get("val_f1"),
        "best_val_roc_auc": best_val_metrics.get("val_roc_auc"),
        "confusion_matrix": best_val_metrics.get("confusion_matrix"),
        "total_duration_seconds": round(total_duration, 2),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Stage 19.2 Phase C Hyperparameter Runner")
    parser.add_argument("--config", default="experiments/stage19/phase_c/configs/phase_c_config.yaml", help="Path to YAML config")
    parser.add_argument("--pilot-only", action="store_true", help="Run only the designated pilot run (C1)")
    parser.add_argument("--run-id", default=None, help="Execute a specific run ID only")
    args = parser.parse_args()

    cfg_path = os.path.join(_PROJECT_ROOT, args.config) if not os.path.isabs(args.config) else args.config
    with open(cfg_path, "r") as f:
        master_cfg = yaml.safe_load(f)

    device = get_device(0)
    runs_to_execute = master_cfg["runs"]

    if args.pilot_only:
        runs_to_execute = [r for r in runs_to_execute if r.get("is_pilot", False)]
        logger.info(f"Pilot mode enabled: executing {len(runs_to_execute)} pilot run(s).")
    elif args.run_id:
        runs_to_execute = [r for r in runs_to_execute if r["run_id"] == args.run_id]
        logger.info(f"Single-run mode enabled: executing run {args.run_id}.")

    all_summaries = []
    res_dir = os.path.join(_PROJECT_ROOT, master_cfg["paths"]["results_dir"])
    os.makedirs(res_dir, exist_ok=True)
    summary_csv = os.path.join(res_dir, "phase_c_master_summary.csv")

    for run_cfg in runs_to_execute:
        summary = run_single_experiment(run_cfg, master_cfg, device)
        all_summaries.append(summary)

        # Update cumulative summary
        if os.path.exists(summary_csv):
            existing_df = pd.read_csv(summary_csv)
            combined_df = pd.concat([existing_df[existing_df["run_id"] != summary["run_id"]], pd.DataFrame([summary])], ignore_index=True)
            combined_df.to_csv(summary_csv, index=False)
        else:
            pd.DataFrame([summary]).to_csv(summary_csv, index=False)

    logger.info("=" * 80)
    logger.info("PHASE C EXECUTION WAVE COMPLETE")
    logger.info(f"Master summary saved to: {summary_csv}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
