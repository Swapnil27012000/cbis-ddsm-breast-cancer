"""Diagnostic script to identify the exact 2 validation records that changed predictions between Stage 15 and Stage 19.

Executes a controlled side-by-side comparison on the exact same checkpoint:
- Mode 1: Stage 15 reproduction (AMP FP16 autocast, batch size 8)
- Mode 2: Stage 19 reproduction (Full FP32 precision, batch size 32)
- Compares probabilities, logits, and binary decisions (tau = 0.50) record by record.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import cv2

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.datasets.stage14_dataloader import load_stage13_manifests, resolve_image_path, TRAIN_MEAN_DEFAULT, TRAIN_STD_DEFAULT
from src.models.stage15_resnet50 import get_stage15_resnet50

def main():
    print("=" * 80)
    print("STAGE 19.2: CONTROLLED RESNET-50 VALIDATION DISCREPANCY REPRODUCTION")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    manifest_dir = os.path.join(_PROJECT_ROOT, "data/metadata/stage13")
    _, val_df, _ = load_stage13_manifests(manifest_dir)
    print(f"Validation Manifest Loaded: {len(val_df)} records")

    ckpt_path = os.path.join(_PROJECT_ROOT, "models/stage15_resnet50/resnet50_best.pt")
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    # Load model
    model = get_stage15_resnet50(in_channels=1, num_classes=1, pretrained=False, dropout_rate=0.3).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    # Pre-load images to guarantee identical inputs
    images = []
    labels = []
    case_keys = []
    patient_ids = []

    for idx, row in val_df.iterrows():
        p = resolve_image_path(str(row["baseline_image_path"]))
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img.shape[:2] != (256, 256):
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        img_float = img.astype(np.float32) / 255.0
        img_norm = (img_float - TRAIN_MEAN_DEFAULT) / max(TRAIN_STD_DEFAULT, 1e-6)
        tensor_img = torch.from_numpy(img_norm).unsqueeze(0).float()
        
        images.append(tensor_img)
        labels.append(int(row["binary_label"]))
        case_keys.append(str(row["case_key"]))
        patient_ids.append(str(row["patient_id"]))

    all_images = torch.stack(images)
    y_true = np.array(labels, dtype=int)

    # 1. Mode 1: Stage 15 Validation Style (AMP FP16, batch size 8)
    amp_logits = []
    with torch.no_grad():
        for i in range(0, len(all_images), 8):
            batch = all_images[i:i+8].to(device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = model(batch)
            else:
                out = model(batch)
            amp_logits.extend(out.squeeze(1).cpu().float().numpy().tolist())

    amp_logits = np.array(amp_logits, dtype=np.float64)
    amp_probs = 1.0 / (1.0 + np.exp(-amp_logits))
    amp_preds = (amp_probs >= 0.50).astype(int)

    # 2. Mode 2: Stage 19 Validation Style (Full FP32, batch size 32)
    fp32_logits = []
    with torch.no_grad():
        for i in range(0, len(all_images), 32):
            batch = all_images[i:i+32].to(device)
            out = model(batch)  # pure FP32
            fp32_logits.extend(out.squeeze(1).cpu().float().numpy().tolist())

    fp32_logits = np.array(fp32_logits, dtype=np.float64)
    fp32_probs = 1.0 / (1.0 + np.exp(-fp32_logits))
    fp32_preds = (fp32_probs >= 0.50).astype(int)

    # Compare
    diff_mask = (amp_preds != fp32_preds)
    num_diffs = np.sum(diff_mask)
    print(f"\nExact number of predictions that flipped between AMP (bs=8) and FP32 (bs=32): {num_diffs}")

    diff_indices = np.where(diff_mask)[0]
    print("\nFlipped Records Details:")
    print("-" * 80)
    for idx in diff_indices:
        print(f"Index: {idx} | Case Key: {case_keys[idx]} | Patient: {patient_ids[idx]}")
        print(f"  True Label:      {y_true[idx]}")
        print(f"  AMP (BS=8):      Logit = {amp_logits[idx]:.6f} -> Prob = {amp_probs[idx]:.6f} -> Pred = {amp_preds[idx]}")
        print(f"  FP32 (BS=32):    Logit = {fp32_logits[idx]:.6f} -> Prob = {fp32_probs[idx]:.6f} -> Pred = {fp32_preds[idx]}")
        print("-" * 80)

    # Save complete diagnostic audit
    audit_df = pd.DataFrame({
        "index": np.arange(len(y_true)),
        "patient_id": patient_ids,
        "case_key": case_keys,
        "binary_label": y_true,
        "amp_logit": amp_logits,
        "amp_prob": amp_probs,
        "amp_pred": amp_preds,
        "fp32_logit": fp32_logits,
        "fp32_prob": fp32_probs,
        "fp32_pred": fp32_preds,
        "prediction_flipped": diff_mask,
    })
    out_csv = os.path.join(_PROJECT_ROOT, "experiments/stage19/results/resnet_amp_vs_fp32_discrepancy_audit.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    audit_df.to_csv(out_csv, index=False)
    print(f"\nFull discrepancy audit table saved to: {out_csv}")

if __name__ == "__main__":
    main()
