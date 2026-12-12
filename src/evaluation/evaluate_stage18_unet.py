"""Stage 18: Zero-Leakage Test Set Evaluation & Visual Proof for Lesion U-Net."""

import argparse
import os
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data.segmentation_dataset import CBISDDSMSegmentationDataset
from src.gpu.device import get_device
from src.models.stage18_unet import Stage18ResidualUNet, mask_to_lesion_overlays


def _box_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return float(inter / max(union, 1e-6))


def _check_view_localization(
    pred_dets: List[Dict], gt_dets: List[Dict], gt_mask: np.ndarray, iou_thresh: float = 0.1
) -> Tuple[bool, bool, bool]:
    """Return (any_hit, iou_hit, center_hit) for a single view."""
    if not pred_dets or not gt_dets:
        return False, False, False

    iou_hit = False
    center_hit = False
    h, w = gt_mask.shape
    for pd_box in pred_dets:
        pb = tuple(pd_box["bbox"])  # (x, y, bw, bh)
        cx = int(round(pb[0] + pb[2] / 2.0))
        cy = int(round(pb[1] + pb[3] / 2.0))
        cx_c = min(max(cx, 0), w - 1)
        cy_c = min(max(cy, 0), h - 1)
        if gt_mask[cy_c, cx_c] > 0.5:
            center_hit = True
        for gt_box in gt_dets:
            gb = tuple(gt_box["bbox"])
            if _box_iou(pb, gb) >= iou_thresh:
                iou_hit = True
            if gb[0] <= cx <= gb[0] + gb[2] and gb[1] <= cy <= gb[1] + gb[3]:
                center_hit = True
    return (iou_hit or center_hit), iou_hit, center_hit


def save_test_prediction_grid(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    test_ds: CBISDDSMSegmentationDataset,
    device: torch.device,
    out_path: str,
    threshold: float = 0.5,
) -> None:
    """Save 2x8 grid comparing Ground Truth (top) vs Predicted Red Contour + Yellow Box (bottom)."""
    multi_idx = test_df[test_df["lesion_count"] > 1].index.tolist()[:2]
    benign_idx = test_df[(test_df["binary_label"] == 0) & (~test_df.index.isin(multi_idx))].index.tolist()[:3]
    malig_idx = test_df[(test_df["binary_label"] == 1) & (~test_df.index.isin(multi_idx))].index.tolist()[:3]
    chosen = (multi_idx + benign_idx + malig_idx)[:8]

    count = len(chosen)
    fig, axes = plt.subplots(2, count, figsize=(3.5 * count, 7.5), dpi=150)
    if count == 1:
        axes = np.expand_dims(axes, axis=1)

    model.eval()
    with torch.no_grad():
        for col, idx in enumerate(chosen):
            img_t, mask_t, meta = test_ds[idx]
            inp = img_t.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                prob = torch.sigmoid(model(inp)).squeeze().float().cpu().numpy()

            img_np = img_t.squeeze(0).numpy()
            gt_np = mask_t.squeeze(0).numpy()

            gt_vis, _ = mask_to_lesion_overlays(img_np, gt_np, threshold=0.5, min_area=1, color_space="RGB")
            pred_vis, dets = mask_to_lesion_overlays(img_np, prob, threshold=threshold, min_area=25, color_space="RGB")

            lbl = "MALIG" if meta["binary_label"] == 1 else "BENIGN"
            axes[0, col].imshow(gt_vis)
            axes[0, col].set_title(f"GT: {meta['view_identifier']}\n{lbl} (L={meta['lesion_count']})", fontsize=8)
            axes[0, col].axis("off")

            top_conf = dets[0]["confidence"] if dets else 0.0
            axes[1, col].imshow(pred_vis)
            axes[1, col].set_title(f"Pred: {len(dets)} box(es) | conf={top_conf:.2f}", fontsize=8)
            axes[1, col].axis("off")

    plt.suptitle("Stage 18 U-Net Unseen Test Set: Ground Truth (Top) vs Predicted Lesion Overlay (Bottom)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 8-sample test prediction grid: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 18: Evaluate Best Lesion U-Net on Unseen Test Set")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ckpt", type=str, default=os.path.join(_PROJECT_ROOT, "models/stage18/best_lesion_unet.pt"))
    args = parser.parse_args()

    test_manifest = os.path.join(_PROJECT_ROOT, "data/metadata/stage18/segmentation_test_manifest.csv")
    test_df = pd.read_csv(test_manifest)
    test_ds = CBISDDSMSegmentationDataset(test_df, split_name="test", image_size=512, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = get_device(0)
    model = Stage18ResidualUNet(in_channels=1, num_classes=1).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt} (Epoch {ckpt.get('epoch')}, Val Dice {ckpt.get('val_dice')})")
    print(f"Evaluating on {len(test_ds)} unseen test views...")

    dice_scores, iou_scores = [], []
    loc_hits, iou_hits, center_hits, non_empty_preds = 0, 0, 0, 0
    smooth = 1e-5

    with torch.no_grad():
        for imgs, masks, _ in test_loader:
            imgs_dev = imgs.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(imgs_dev)
                probs = torch.sigmoid(logits).float().cpu().numpy()

            masks_np = masks.numpy()
            for i in range(imgs.size(0)):
                prob = probs[i, 0]
                gt = masks_np[i, 0]
                pred_bin = (prob >= args.threshold).astype(np.float32)

                inter = float(np.sum(pred_bin * gt))
                p_sum = float(np.sum(pred_bin))
                g_sum = float(np.sum(gt))
                dice = (2.0 * inter + smooth) / (p_sum + g_sum + smooth)
                iou = (inter + smooth) / (p_sum + g_sum - inter + smooth)
                dice_scores.append(dice)
                iou_scores.append(iou)

                img_np = imgs[i, 0].numpy()
                _, gt_dets = mask_to_lesion_overlays(img_np, gt, threshold=0.5, min_area=1, color_space="RGB")
                _, pred_dets = mask_to_lesion_overlays(img_np, prob, threshold=args.threshold, min_area=25, color_space="RGB")
                if pred_dets:
                    non_empty_preds += 1
                any_h, iou_h, ctr_h = _check_view_localization(pred_dets, gt_dets, gt, iou_thresh=0.1)
                loc_hits += int(any_h)
                iou_hits += int(iou_h)
                center_hits += int(ctr_h)

    n = len(test_ds)
    print(f"Test Views: {n}")
    print(f"Mean Test Dice Score: {np.mean(dice_scores):.4f} (Median: {np.median(dice_scores):.4f})")
    print(f"Mean Test IoU:        {np.mean(iou_scores):.4f} (Median: {np.median(iou_scores):.4f})")
    print(f"Views w/ Pred Box:    {non_empty_preds}/{n} ({100.0 * non_empty_preds / n:.2f}%)")
    print(f"Lesion Detection Recall (IoU>=0.1 or Center Hit): {loc_hits}/{n} ({100.0 * loc_hits / n:.2f}%)")
    print(f"  - Box IoU >= 0.1 Recall: {iou_hits}/{n} ({100.0 * iou_hits / n:.2f}%)")
    print(f"  - Center-Point Hit Recall: {center_hits}/{n} ({100.0 * center_hits / n:.2f}%)")

    out_grid = os.path.join(_PROJECT_ROOT, "outputs/stage18_test_predictions.png")
    save_test_prediction_grid(model, test_df, test_ds, device, out_grid, threshold=args.threshold)


if __name__ == "__main__":
    main()

