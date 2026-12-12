"""Shared data, preprocessing, and frozen-model inference utilities for Streamlit."""

import hashlib
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
# pyrefly: ignore[missing-import]
import streamlit as st
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.datasets.stage14_dataloader import (
    TRAIN_MEAN_DEFAULT,
    TRAIN_STD_DEFAULT,
    resolve_image_path,
)
from src.gpu.device import get_device
from src.models.baseline_cnn import get_baseline_cnn
from src.models.stage15_resnet50 import get_stage15_resnet50
from src.models.stage16_densenet import get_stage16_densenet121
from src.models.stage16_efficientnet import get_stage16_efficientnet_b0
from src.preprocessing.baseline_preprocessing import (
    detect_breast_region_conservative,
    load_baseline_config,
    normalize_intensity_robust,
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "ResNet-50": {
        "key": "resnet50",
        "params": "23,503,809",
        "checkpoint": "models/stage15_resnet50/resnet50_best.pt",
        "factory": lambda: get_stage15_resnet50(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.3),
        "test_acc": 0.6739,
        "test_sens": 0.6304,
        "test_spec": 0.7028,
        "test_auc": 0.7380,
        "val_auc": 0.8326,
        "thresholds": {
            "Default (τ = 0.50)": 0.50,
            "Screening ≥85% Val Sens (τ = 0.32)": 0.32,
            "F1-Optimal Val (τ = 0.36)": 0.36,
        },
    },
    "DenseNet-121": {
        "key": "densenet121",
        "params": "6,948,609",
        "checkpoint": "models/stage16_densenet121/densenet121_best_loss.pt",
        "factory": lambda: get_stage16_densenet121(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.3),
        "test_acc": 0.6335,
        "test_sens": 0.8171,
        "test_spec": 0.5116,
        "test_auc": 0.7479,
        "val_auc": 0.8214,
        "thresholds": {
            "Default (τ = 0.50)": 0.50,
            "Screening ≥85% Val Sens (τ = 0.48)": 0.48,
            "Biopsy Reduction / Youden J (τ = 0.72)": 0.72,
        },
    },
    "EfficientNet-B0": {
        "key": "efficientnet_b0",
        "params": "4,008,253",
        "checkpoint": "models/stage16_efficientnet_b0/efficientnet_b0_best_loss.pt",
        "factory": lambda: get_stage16_efficientnet_b0(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.2),
        "test_acc": 0.6506,
        "test_sens": 0.7510,
        "test_spec": 0.5840,
        "test_auc": 0.7383,
        "val_auc": 0.8076,
        "thresholds": {
            "Default (τ = 0.50)": 0.50,
            "Screening ≥85% Val Sens (τ = 0.36)": 0.36,
            "Biopsy Reduction / Youden J (τ = 0.62)": 0.62,
        },
    },
    "Baseline CNN": {
        "key": "baseline_cnn",
        "params": "421,601",
        "checkpoint": "models/stage14_baseline_cnn/baseline_cnn_best.pt",
        "factory": lambda: get_baseline_cnn(in_channels=1, num_classes=1, dropout_rate=0.4),
        "test_acc": 0.5932,
        "test_sens": 0.7237,
        "test_spec": 0.5065,
        "test_auc": 0.6670,
        "val_auc": None,
        "thresholds": {
            "Default (τ = 0.50)": 0.50,
        },
    },
}


def project_path(rel_path: str) -> str:
    """Resolve repository-relative path reliably across host and Docker."""
    return os.path.join(_PROJECT_ROOT, rel_path)


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for uploaded image bytes."""
    return hashlib.sha256(data).hexdigest()


@st.cache_data
def load_stage17_comparison() -> Optional[pd.DataFrame]:
    """Load frozen Stage 17 test comparison CSV."""
    p = project_path("results/stage17/stage17_1_model_comparison.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def load_stage19_summary() -> Optional[pd.DataFrame]:
    """Load Stage 19 Phase B cross-model threshold summary CSV."""
    p = project_path("experiments/stage19/results/stage19_phase_b_cross_model_threshold_summary.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def load_val_sample_catalog(limit: int = 12) -> List[Dict[str, Any]]:
    """Load a small deterministic list of CBIS-DDSM validation baseline images for demo."""
    val_csv = project_path("data/metadata/stage13/classification_val_manifest.csv")
    if not os.path.exists(val_csv):
        return []
    df = pd.read_csv(val_csv)
    benign = df[df["binary_label"] == 0].head(limit // 2)
    malignant = df[df["binary_label"] == 1].head(limit - (limit // 2))
    subset = pd.concat([benign, malignant], ignore_index=True)

    samples = []
    for _, row in subset.iterrows():
        resolved = resolve_image_path(str(row.get("baseline_image_path", "")))
        if os.path.exists(resolved):
            samples.append(
                {
                    "case_key": str(row.get("case_key", "")),
                    "patient_id": str(row.get("patient_id", "")),
                    "view": f"{row.get('left_or_right_breast', '')} {row.get('image_view', '')}".strip(),
                    "abnormality": str(row.get("abnormality_category", "")),
                    "pathology": str(row.get("pathology", "")),
                    "binary_label": int(row.get("binary_label", 0)),
                    "path": resolved,
                }
            )
    return samples


def apply_stage5_baseline(img_gray: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply Stage 5 conservative breast-region cropping and p1–p99 normalization."""
    cfg = load_baseline_config()
    bbox, area_ratio, crop_applied, status, notes = detect_breast_region_conservative(img_gray, cfg)
    if crop_applied:
        x, y, w, h = bbox
        cropped = img_gray[y : y + h, x : x + w]
    else:
        cropped = img_gray

    norm_cfg = cfg.get("normalization", {})
    p_low_pct = float(norm_cfg.get("lower_percentile", 1.0))
    p_high_pct = float(norm_cfg.get("upper_percentile", 99.0))
    norm_f32, p_low, p_high = normalize_intensity_robust(cropped, p_low_pct, p_high_pct)
    baseline_u8 = np.clip(np.round(norm_f32 * 255.0), 0, 255).astype(np.uint8)

    info = {
        "crop_applied": crop_applied,
        "bbox": bbox,
        "area_ratio": area_ratio,
        "status": status,
        "notes": notes,
        "p_low": p_low,
        "p_high": p_high,
        "output_shape": list(baseline_u8.shape),
    }
    return baseline_u8, info


def preprocess_for_inference(
    img_gray: np.ndarray,
    apply_stage5: bool = False,
    adapt_external_intensity: bool = False,
) -> Tuple[torch.Tensor, np.ndarray, Optional[Dict[str, Any]], Dict[str, float]]:
    """Apply Stage 14/15/16 inference preprocessing with optional Stage 5 crop/norm and external intensity adaptation."""
    stage5_info = None
    src_img = img_gray
    if apply_stage5:
        src_img, stage5_info = apply_stage5_baseline(img_gray)

    resized = cv2.resize(src_img, (256, 256), interpolation=cv2.INTER_AREA)
    img_float = resized.astype(np.float32) / 255.0
    img_mean = float(np.mean(img_float))
    img_std = float(np.std(img_float))

    if adapt_external_intensity:
        img_norm = (img_float - img_mean) / max(img_std, 1e-6)
    else:
        img_norm = (img_float - TRAIN_MEAN_DEFAULT) / TRAIN_STD_DEFAULT

    intensity_stats = {
        "img_mean": img_mean,
        "img_std": img_std,
        "tensor_mean": float(np.mean(img_norm)),
        "tensor_std": float(np.std(img_norm)),
    }
    tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float()
    return tensor, resized, stage5_info, intensity_stats


def apply_visual_filters(
    img_gray: np.ndarray,
    denoise_method: str = "None",
    kernel_size: int = 3,
    use_clahe: bool = False,
    clahe_clip: float = 2.0,
    tile_grid: int = 8,
    use_unsharp: bool = False,
    unsharp_amount: float = 1.0,
) -> Dict[str, Any]:
    """Apply interactive visual preprocessing filters (for exploration only) and compute image metrics."""
    # Downscale oversized (>1024px) scans for responsive interactive preview & SSIM
    h, w = img_gray.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1024:
        scale = 1024.0 / max_dim
        base_img = cv2.resize(img_gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        base_img = img_gray

    out = base_img.copy()

    if denoise_method == "Median":
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        out = cv2.medianBlur(out, k)
    elif denoise_method == "Bilateral":
        out = cv2.bilateralFilter(out, d=5, sigmaColor=50, sigmaSpace=50)
    elif denoise_method == "Gaussian":
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        out = cv2.GaussianBlur(out, (k, k), 0)

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(tile_grid, tile_grid))
        out = clahe.apply(out)

    if use_unsharp:
        blurred = cv2.GaussianBlur(out, (3, 3), 1.0)
        out = cv2.addWeighted(out, 1.0 + float(unsharp_amount), blurred, -float(unsharp_amount), 0)

    # Compute Shannon entropy and PSNR/SSIM relative to baseline preview
    hist = np.bincount(out.ravel(), minlength=256).astype(np.float64)
    probs = hist[hist > 0] / hist.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))

    if np.array_equal(base_img, out):
        psnr_val = float("inf")
        ssim_val = 1.0
    else:
        psnr_val = float(peak_signal_noise_ratio(base_img, out, data_range=255))
        ssim_val = float(structural_similarity(base_img, out, data_range=255))

    return {
        "base_image": base_img,
        "image": out,
        "entropy": entropy,
        "psnr": psnr_val,
        "ssim": ssim_val,
    }


@st.cache_resource
def load_frozen_model(model_name: str) -> Tuple[torch.nn.Module, torch.device, Dict[str, Any]]:
    """Load frozen checkpoint in FP32 eval mode."""
    spec = MODEL_SPECS[model_name]
    ckpt_path = project_path(spec["checkpoint"])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = get_device(0)
    model = spec["factory"]().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        meta = {"epoch": ckpt.get("epoch"), "val_loss": ckpt.get("val_loss")}
    else:
        model.load_state_dict(ckpt)
        meta = {"epoch": None, "val_loss": None}
    model.eval()
    return model, device, meta


def run_single_inference(
    model_name: str,
    img_gray: np.ndarray,
    threshold: float,
    apply_stage5: bool = False,
    adapt_external_intensity: bool = False,
) -> Dict[str, Any]:
    """Run deterministic FP32 inference on a single grayscale mammogram."""
    model, device, ckpt_meta = load_frozen_model(model_name)
    tensor, preview_256, stage5_info, intensity_stats = preprocess_for_inference(
        img_gray,
        apply_stage5=apply_stage5,
        adapt_external_intensity=adapt_external_intensity,
    )

    t0 = time.time()
    with torch.no_grad():
        logits = model(tensor.to(device))
        prob = float(torch.sigmoid(logits).item())
        logit = float(logits.item())
    latency_ms = (time.time() - t0) * 1000.0

    pred_class = 1 if prob >= threshold else 0
    return {
        "model_name": model_name,
        "device": str(device),
        "tensor_shape": list(tensor.shape),
        "logit": logit,
        "probability": prob,
        "threshold": threshold,
        "predicted_class": pred_class,
        "predicted_label": "MALIGNANT" if pred_class == 1 else "BENIGN",
        "latency_ms": latency_ms,
        "preview_256": preview_256,
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "apply_stage5": apply_stage5,
        "adapt_external_intensity": adapt_external_intensity,
        "stage5_info": stage5_info,
        "intensity_stats": intensity_stats,
    }
