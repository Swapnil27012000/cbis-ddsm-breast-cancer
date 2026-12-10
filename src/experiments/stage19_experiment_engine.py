"""Stage 19: Controlled Accuracy Improvement Experiment Engine.

Orchestrates controlled clinical and architectural improvement experiments for CBIS-DDSM:
- Phase A: Validation-only baseline reproduction from existing checkpoints
- Phase B: Post-hoc validation decision threshold optimization (zero retraining)
- Phase C: Systematic learning rate and weight decay search
- Phase D: Conservative, clinically appropriate data augmentation
- Phase E: Resolution scaling (256x256, 384x384, 512x512) within 4 GB VRAM budget
- Phase F: Controlled preprocessing ablations (Baseline, CLAHE, Unsharp, Median)

Methodological Guarantees:
1. Strict Patient Isolation: Train, Val, and Test share zero patient IDs.
2. Zero Test Contamination: Test set is NEVER touched during hyperparameter tuning,
   threshold selection, or preprocessing ablation.
3. Immutability: All existing checkpoints (Stages 14-16), manifests (Stage 13),
   and reports (Stages 17-18) are preserved untouched.
4. Comprehensive Logging: Every run (successful or failed) is recorded with complete
   clinical metrics, confusion matrices, and execution metadata.
"""

import argparse
import datetime
import json
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Set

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
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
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
from src.gpu.gpu_utils import clean_gpu_memory, empty_cache
from src.models.stage15_resnet50 import get_stage15_resnet50
from src.models.stage16_densenet import get_stage16_densenet121
from src.models.stage16_efficientnet import get_stage16_efficientnet_b0
from src.utils.logger import setup_logger

logger = setup_logger("Stage19Engine")

# Positive class weighting scalar from training manifest (1,324 benign vs 915 malignant)
POS_WEIGHT_SCALAR = 1324.0 / 915.0  # 1.446995


def set_seed(seed: int = 42) -> None:
    """Set random seed across all libraries for deterministic execution."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.50,
    pos_weight: float = POS_WEIGHT_SCALAR,
) -> Dict[str, Any]:
    """Compute complete set of clinical and probabilistic metrics."""
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = int(len(y_true))

    acc = float(accuracy_score(y_true, y_pred))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        auc = float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else None
    except Exception:
        auc = None

    eps = 1e-12
    p_clipped = np.clip(y_probs, eps, 1.0 - eps)
    unweighted_losses = -(y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
    unweighted_bce = float(np.mean(unweighted_losses))

    weighted_losses = -(pos_weight * y_true * np.log(p_clipped) + (1.0 - y_true) * np.log(1.0 - p_clipped))
    weighted_bce = float(np.mean(weighted_losses))

    # Youden's J statistic
    youden_j = sens + spec - 1.0

    return {
        "total_samples": total,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "youden_j": round(youden_j, 4),
        "unweighted_bce_loss": round(unweighted_bce, 5),
        "weighted_bce_loss": round(weighted_bce, 5),
        "decision_threshold": round(threshold, 4),
    }


class Stage19Dataset(Dataset):
    """Augmented, resolution-aware, preprocessing-flexible PyTorch Dataset."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split_name: str = "train",
        image_size: Tuple[int, int] = (256, 256),
        normalize_mean: float = TRAIN_MEAN_DEFAULT,
        normalize_std: float = TRAIN_STD_DEFAULT,
        augmentation_recipe: Optional[Dict[str, Any]] = None,
        preprocessing_mode: str = "c1_baseline",
    ):
        self.split_name = split_name
        self.image_size = image_size
        self.normalize_mean = normalize_mean
        self.normalize_std = max(normalize_std, 1e-6)
        self.preprocessing_mode = preprocessing_mode
        self.df = manifest_df.reset_index(drop=True)

        self.apply_aug = (split_name == "train") and (augmentation_recipe is not None)
        self.aug_cfg = augmentation_recipe or {}

        # Resolve paths
        self.image_paths = [resolve_image_path(str(p)) for p in self.df.get("baseline_image_path", [])]
        self.labels = [int(lbl) for lbl in self.df.get("binary_label", [])]
        self.patient_ids = [str(pid) for pid in self.df.get("patient_id", [])]
        self.case_keys = [str(ck) for ck in self.df.get("case_key", [])]

    def __len__(self) -> int:
        return len(self.df)

    def _apply_preprocessing(self, img: np.ndarray) -> np.ndarray:
        """Apply controlled preprocessing on-the-fly."""
        if self.preprocessing_mode == "c1_baseline":
            return img

        elif self.preprocessing_mode == "c2_clahe":
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(img)

        elif self.preprocessing_mode == "c3_unsharp":
            # Unsharp masking: original + strength * (original - gaussian_blurred)
            blurred = cv2.GaussianBlur(img, (3, 3), 1.0)
            detail = cv2.subtract(img, blurred)
            sharp = cv2.addWeighted(img, 1.0, detail, 1.0, 0)
            return sharp

        elif self.preprocessing_mode == "c5_median":
            # 3x3 median filtering
            return cv2.medianBlur(img, 3)

        return img

    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """Apply conservative, clinically valid mammography augmentations."""
        # 1. Random horizontal flip (physiological: breasts are bilateral)
        h_flip_p = self.aug_cfg.get("horizontal_flip_p", 0.5)
        if np.random.rand() < h_flip_p:
            img = cv2.flip(img, 1)

        # 2. Subtle rotation (+/- degrees)
        rot_deg = self.aug_cfg.get("rotation_degrees", 0)
        if rot_deg > 0:
            angle = np.random.uniform(-rot_deg, rot_deg)
            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # 3. Subtle scaling (0.95 to 1.05)
        scale_range = self.aug_cfg.get("scale_range", None)
        if scale_range and len(scale_range) == 2:
            scale = np.random.uniform(scale_range[0], scale_range[1])
            h, w = img.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            scaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            if scale > 1.0:
                # Center crop back to original dimensions
                start_y = (new_h - h) // 2
                start_x = (new_w - w) // 2
                img = scaled[start_y:start_y + h, start_x:start_x + w]
            else:
                # Pad back to original dimensions
                pad_y = (h - new_h) // 2
                pad_x = (w - new_w) // 2
                padded = np.zeros((h, w), dtype=img.dtype)
                padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = scaled
                img = padded

        # 4. Subtle brightness/contrast jitter
        b_jitter = self.aug_cfg.get("brightness_jitter", 0.0)
        c_jitter = self.aug_cfg.get("contrast_jitter", 0.0)
        if b_jitter > 0 or c_jitter > 0:
            alpha = 1.0 + np.random.uniform(-c_jitter, c_jitter)
            beta = np.random.uniform(-b_jitter * 255.0, b_jitter * 255.0)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((self.image_size[0], self.image_size[1]), dtype=np.uint8)
        else:
            if img.shape[:2] != self.image_size:
                img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

        # Apply preprocessing
        img = self._apply_preprocessing(img)

        # Apply training-only augmentation
        if self.apply_aug:
            img = self._apply_augmentation(img)

        # Normalization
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


def get_model_by_name(model_name: str, device: torch.device, pretrained: bool = True) -> nn.Module:
    """Instantiate target model architecture with 1-channel luminance adaptation."""
    name = model_name.lower()
    if name == "resnet50":
        return get_stage15_resnet50(in_channels=1, num_classes=1, pretrained=pretrained, dropout_rate=0.3).to(device)
    elif name == "densenet121":
        return get_stage16_densenet121(in_channels=1, num_classes=1, pretrained=pretrained, dropout_rate=0.3).to(device)
    elif name == "efficientnet_b0":
        return get_stage16_efficientnet_b0(in_channels=1, num_classes=1, pretrained=pretrained, dropout_rate=0.2).to(device)
    else:
        raise ValueError(f"Unknown architecture: {model_name}")


class Stage19ExperimentEngine:
    """Master orchestrator for Stage 19 controlled improvement experiments."""

    def __init__(self, config_path: str = "experiments/stage19/configs/stage19_config.yaml"):
        resolved_config = resolve_image_path(config_path)
        with open(resolved_config, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.root_dir = _PROJECT_ROOT
        self.device = get_device("auto")
        self.results_dir = os.path.join(self.root_dir, self.cfg["paths"]["results_dir"])
        self.checkpoints_dir = os.path.join(self.root_dir, self.cfg["paths"]["checkpoints_dir"])
        self.logs_dir = os.path.join(self.root_dir, self.cfg["paths"]["logs_dir"])
        self.master_csv_path = os.path.join(self.results_dir, "stage19_master_experiments.csv")

        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        # Load Stage 13 manifests
        manifest_dir = os.path.join(self.root_dir, self.cfg["paths"]["manifest_dir"])
        self.train_df, self.val_df, self.test_df = load_stage13_manifests(manifest_dir)

        # Audit split integrity immediately
        self.audit_results = audit_dataset_splits_and_leakage(self.train_df, self.val_df, self.test_df)
        if not self.audit_results["leakage_free"]:
            raise ValueError(f"Patient leakage detected across manifests: {self.audit_results}")

        logger.info(
            f"Stage 19 Initialized. Train: {len(self.train_df)} ({self.audit_results['train_patients']} pats) | "
            f"Val: {len(self.val_df)} ({self.audit_results['val_patients']} pats) | "
            f"Test: {len(self.test_df)} ({self.audit_results['test_patients']} pats, HELD BACK)"
        )

    def log_experiment_run(self, run_record: Dict[str, Any]) -> None:
        """Append experiment outcome to master CSV and JSON log."""
        run_record["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        df_row = pd.DataFrame([run_record])
        if os.path.exists(self.master_csv_path):
            df_row.to_csv(self.master_csv_path, mode="a", header=False, index=False)
        else:
            df_row.to_csv(self.master_csv_path, mode="w", header=True, index=False)

        json_path = os.path.join(self.logs_dir, f"{run_record.get('run_id', 'run')}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(run_record, f, indent=2)

    # --------------------------------------------------------------------------
    # Phase A: Reproduce Validation-Only Baseline
    # --------------------------------------------------------------------------
    def run_phase_a(self) -> List[Dict[str, Any]]:
        """Evaluate existing checkpoints strictly against the validation set."""
        logger.info("Executing Phase A: Validation-Only Baseline Reproduction...")
        baseline_refs = self.cfg["reference_test_baselines"]
        results = []

        val_ds = Stage19Dataset(self.val_df, split_name="val", image_size=(256, 256))
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

        for model_key, ref_info in baseline_refs.items():
            run_id = f"phase_a_val_baseline_{model_key}"
            ckpt_path = os.path.join(self.root_dir, ref_info["checkpoint_path"])

            if not os.path.exists(ckpt_path):
                logger.warning(f"Checkpoint not found for {model_key}: {ckpt_path}")
                self.log_experiment_run({
                    "run_id": run_id,
                    "phase": "A",
                    "model": model_key,
                    "status": "FAILED",
                    "error": f"Checkpoint not found: {ckpt_path}",
                })
                continue

            model = get_model_by_name(model_key, self.device, pretrained=False)
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                model.load_state_dict(ckpt)

            model.eval()
            all_probs, all_targets = [], []
            start_time = time.time()

            with torch.no_grad():
                for imgs, targets, _ in val_loader:
                    imgs = imgs.to(self.device)
                    logits = model(imgs)
                    probs = torch.sigmoid(logits)
                    all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
                    all_targets.extend(targets.cpu().numpy().tolist())

            duration = time.time() - start_time
            metrics = compute_comprehensive_metrics(
                np.array(all_targets, dtype=int),
                np.array(all_probs, dtype=float),
                threshold=0.50,
            )

            record = {
                "run_id": run_id,
                "phase": "A",
                "model": model_key,
                "status": "SUCCESS",
                "checkpoint_path": ref_info["checkpoint_path"],
                "duration_seconds": round(duration, 2),
                "val_samples": len(all_targets),
                "accuracy": metrics["accuracy"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
                "precision": metrics["precision"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
                "unweighted_bce_loss": metrics["unweighted_bce_loss"],
                "weighted_bce_loss": metrics["weighted_bce_loss"],
                "confusion_matrix": str(metrics["confusion_matrix"]),
                "reference_test_accuracy": ref_info["accuracy"],
                "reference_test_roc_auc": ref_info["roc_auc"],
            }
            self.log_experiment_run(record)
            results.append(record)
            logger.info(f"[{model_key.upper()} Val Baseline] Acc: {metrics['accuracy']} | Sens: {metrics['sensitivity']} | Spec: {metrics['specificity']} | AUC: {metrics['roc_auc']}")

        return results

    # --------------------------------------------------------------------------
    # Phase B: Validation Threshold Tuning Without Retraining
    # --------------------------------------------------------------------------
    def run_phase_b(self) -> Dict[str, Any]:
        """Sweep decision thresholds on validation probabilities to optimize clinical objectives."""
        logger.info("Executing Phase B: Post-Hoc Validation Threshold Optimization...")
        baseline_refs = self.cfg["reference_test_baselines"]
        threshold_results = {}

        val_ds = Stage19Dataset(self.val_df, split_name="val", image_size=(256, 256))
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

        tau_range = np.arange(
            self.cfg["experiment_phases"]["phase_b_threshold_tuning"]["threshold_range"]["start"],
            self.cfg["experiment_phases"]["phase_b_threshold_tuning"]["threshold_range"]["end"] + 1e-5,
            self.cfg["experiment_phases"]["phase_b_threshold_tuning"]["threshold_range"]["step"],
        )

        for model_key, ref_info in baseline_refs.items():
            ckpt_path = os.path.join(self.root_dir, ref_info["checkpoint_path"])
            if not os.path.exists(ckpt_path):
                continue

            model = get_model_by_name(model_key, self.device, pretrained=False)
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                model.load_state_dict(ckpt)
            model.eval()

            all_probs, all_targets = [], []
            with torch.no_grad():
                for imgs, targets, _ in val_loader:
                    imgs = imgs.to(self.device)
                    probs = torch.sigmoid(model(imgs))
                    all_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
                    all_targets.extend(targets.cpu().numpy().tolist())

            y_true = np.array(all_targets, dtype=int)
            y_probs = np.array(all_probs, dtype=float)

            sweep_records = []
            best_f1, best_f1_tau = -1.0, 0.50
            best_j, best_j_tau = -1.0, 0.50
            high_sens_85_record = None

            for tau in tau_range:
                tau = float(round(tau, 3))
                m = compute_comprehensive_metrics(y_true, y_probs, threshold=tau)
                sweep_records.append(m)

                if m["f1_score"] > best_f1:
                    best_f1 = m["f1_score"]
                    best_f1_tau = tau

                if m["youden_j"] > best_j:
                    best_j = m["youden_j"]
                    best_j_tau = tau

                if m["sensitivity"] >= 0.85:
                    if (high_sens_85_record is None) or (m["specificity"] > high_sens_85_record["specificity"]):
                        high_sens_85_record = m

            # Save threshold curve data
            sweep_df = pd.DataFrame(sweep_records)
            curve_csv_path = os.path.join(self.results_dir, f"phase_b_threshold_sweep_{model_key}.csv")
            sweep_df.to_csv(curve_csv_path, index=False)

            model_opt_record = {
                "run_id": f"phase_b_threshold_tuning_{model_key}",
                "phase": "B",
                "model": model_key,
                "status": "SUCCESS",
                "default_threshold_0_50": compute_comprehensive_metrics(y_true, y_probs, 0.50),
                "f1_optimal_threshold": best_f1_tau,
                "f1_optimal_metrics": compute_comprehensive_metrics(y_true, y_probs, best_f1_tau),
                "youden_j_optimal_threshold": best_j_tau,
                "youden_j_optimal_metrics": compute_comprehensive_metrics(y_true, y_probs, best_j_tau),
                "high_sensitivity_85_metrics": high_sens_85_record,
            }
            self.log_experiment_run(model_opt_record)
            threshold_results[model_key] = model_opt_record

        return threshold_results

    # --------------------------------------------------------------------------
    # Validation-Guided Model Training Loop (Phases C, D, E, F)
    # --------------------------------------------------------------------------
    def train_controlled_experiment(
        self,
        experiment_id: str,
        phase: str,
        model_name: str,
        learning_rate: float,
        weight_decay: float,
        epochs: int = 15,
        batch_size: int = 8,
        accum_steps: int = 2,
        image_size: Tuple[int, int] = (256, 256),
        augmentation_recipe: Optional[Dict[str, Any]] = None,
        preprocessing_mode: str = "c1_baseline",
        seed: int = 42,
        early_stopping_patience: int = 5,
    ) -> Dict[str, Any]:
        """Unified training loop strictly isolated to train fitting and validation selection."""
        set_seed(seed)
        clean_gpu_memory()

        ckpt_phase_dir = os.path.join(self.checkpoints_dir, f"phase_{phase.lower()}")
        os.makedirs(ckpt_phase_dir, exist_ok=True)
        best_ckpt_path = os.path.join(ckpt_phase_dir, f"{experiment_id}_best.pt")

        train_ds = Stage19Dataset(
            self.train_df,
            split_name="train",
            image_size=image_size,
            augmentation_recipe=augmentation_recipe,
            preprocessing_mode=preprocessing_mode,
        )
        val_ds = Stage19Dataset(
            self.val_df,
            split_name="val",
            image_size=image_size,
            augmentation_recipe=None,
            preprocessing_mode=preprocessing_mode,
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        try:
            model = get_model_by_name(model_name, self.device, pretrained=True)
        except Exception as e:
            err_record = {
                "run_id": experiment_id,
                "phase": phase,
                "model": model_name,
                "status": "FAILED",
                "error": f"Model initialization failed: {str(e)}",
            }
            self.log_experiment_run(err_record)
            return err_record

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        pos_weight = torch.tensor([POS_WEIGHT_SCALAR], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        scaler = torch.amp.GradScaler("cuda") if self.device.type == "cuda" else None

        best_val_loss = float("inf")
        best_val_auc = 0.0
        best_val_epoch = 0
        best_val_metrics = {}
        patience_counter = 0

        start_time = time.time()
        logger.info(f"Starting {experiment_id} | Model: {model_name} | LR: {learning_rate} | WD: {weight_decay} | Res: {image_size} | Mode: {preprocessing_mode}")

        try:
            for epoch in range(1, epochs + 1):
                # Training epoch
                model.train()
                train_loss_accum = 0.0
                train_steps = 0
                optimizer.zero_grad()

                for step, (images, targets, _) in enumerate(train_loader):
                    images = images.to(self.device)
                    targets = targets.to(self.device).unsqueeze(1)

                    if scaler and self.device.type == "cuda":
                        with torch.amp.autocast("cuda"):
                            logits = model(images)
                            loss = criterion(logits, targets) / accum_steps
                        scaler.scale(loss).backward()
                        if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                    else:
                        logits = model(images)
                        loss = criterion(logits, targets) / accum_steps
                        loss.backward()
                        if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                            optimizer.step()
                            optimizer.zero_grad()

                    train_loss_accum += loss.item() * accum_steps
                    train_steps += 1

                epoch_train_loss = train_loss_accum / max(train_steps, 1)

                # Validation epoch (strictly on validation set)
                model.eval()
                val_probs, val_targets = [], []
                val_loss_accum = 0.0
                val_steps = 0

                with torch.no_grad():
                    for images, targets, _ in val_loader:
                        images = images.to(self.device)
                        targets = targets.to(self.device).unsqueeze(1)
                        logits = model(images)
                        loss = criterion(logits, targets)
                        probs = torch.sigmoid(logits)

                        val_loss_accum += loss.item()
                        val_steps += 1
                        val_probs.extend(probs.squeeze(1).cpu().numpy().tolist())
                        val_targets.extend(targets.squeeze(1).cpu().numpy().tolist())

                epoch_val_loss = val_loss_accum / max(val_steps, 1)
                scheduler.step(epoch_val_loss)

                val_metrics = compute_comprehensive_metrics(
                    np.array(val_targets, dtype=int),
                    np.array(val_probs, dtype=float),
                    threshold=0.50,
                )
                curr_auc = val_metrics["roc_auc"] or 0.0

                logger.info(
                    f"[{experiment_id}] Epoch {epoch}/{epochs} - Train Loss: {epoch_train_loss:.4f} | "
                    f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_metrics['accuracy']} | Val AUC: {curr_auc:.4f}"
                )

                # Checkpoint tracking on validation loss
                if epoch_val_loss < best_val_loss:
                    best_val_loss = epoch_val_loss
                    best_val_auc = curr_auc
                    best_val_epoch = epoch
                    best_val_metrics = val_metrics
                    patience_counter = 0

                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": best_val_loss,
                        "val_metrics": best_val_metrics,
                        "config": {
                            "model": model_name,
                            "learning_rate": learning_rate,
                            "weight_decay": weight_decay,
                            "image_size": image_size,
                            "seed": seed,
                            "mode": preprocessing_mode,
                        },
                    }, best_ckpt_path)
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping triggered at epoch {epoch} (patience={early_stopping_patience}).")
                        break

            duration = time.time() - start_time
            record = {
                "run_id": experiment_id,
                "phase": phase,
                "model": model_name,
                "status": "SUCCESS",
                "random_seed": seed,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "accum_steps": accum_steps,
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "preprocessing_mode": preprocessing_mode,
                "augmentation": bool(augmentation_recipe),
                "total_duration_seconds": round(duration, 2),
                "best_val_epoch": best_val_epoch,
                "best_val_loss": round(best_val_loss, 5),
                "accuracy": best_val_metrics.get("accuracy"),
                "sensitivity": best_val_metrics.get("sensitivity"),
                "specificity": best_val_metrics.get("specificity"),
                "precision": best_val_metrics.get("precision"),
                "f1_score": best_val_metrics.get("f1_score"),
                "roc_auc": best_val_metrics.get("roc_auc"),
                "confusion_matrix": str(best_val_metrics.get("confusion_matrix")),
                "checkpoint_path": best_ckpt_path,
            }
            self.log_experiment_run(record)
            return record

        except torch.cuda.OutOfMemoryError as oom:
            clean_gpu_memory()
            duration = time.time() - start_time
            oom_record = {
                "run_id": experiment_id,
                "phase": phase,
                "model": model_name,
                "status": "FAILED_OOM",
                "random_seed": seed,
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "batch_size": batch_size,
                "total_duration_seconds": round(duration, 2),
                "error": f"CUDA Out of Memory: {str(oom)}",
            }
            self.log_experiment_run(oom_record)
            logger.error(f"[{experiment_id}] CUDA OOM Error encountered! Recorded in log.")
            return oom_record

        except Exception as e:
            duration = time.time() - start_time
            err_record = {
                "run_id": experiment_id,
                "phase": phase,
                "model": model_name,
                "status": "FAILED",
                "total_duration_seconds": round(duration, 2),
                "error": str(e),
            }
            self.log_experiment_run(err_record)
            logger.error(f"[{experiment_id}] Failure encountered: {str(e)}")
            return err_record


def main():
    """CLI entry point for Stage 19 Experiment Engine."""
    parser = argparse.ArgumentParser(description="Stage 19 Controlled Improvement Experiment Engine")
    parser.add_argument("--config", type=str, default="experiments/stage19/configs/stage19_config.yaml", help="Path to config YAML")
    parser.add_argument("--dry-run", action="store_true", help="Audit dataset splits and environment without training")
    parser.add_argument("--phase", type=str, choices=["A", "B", "C", "D", "E", "F", "all"], default="dry-run", help="Experiment phase to run")
    args = parser.parse_args()

    engine = Stage19ExperimentEngine(config_path=args.config)
    print("Stage 19 Engine initialized successfully. Audit verified zero patient leakage.")
    print(f"Train Records: {len(engine.train_df)} | Val Records: {len(engine.val_df)} | Test Records: {len(engine.test_df)} (Isolated)")


if __name__ == "__main__":
    main()
