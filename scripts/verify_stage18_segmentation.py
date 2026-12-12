"""Verify 100% of Stage 18 segmentation manifests/masks and generate 4x4 alignment grid."""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data.build_segmentation_manifests import build_segmentation_manifests
from src.data.segmentation_dataset import CBISDDSMSegmentationDataset


def draw_contour_and_bbox(img_01: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Overlay red lesion contour and yellow bounding box onto grayscale [0, 1] image."""
    img_u8 = np.clip(img_01 * 255.0, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    mask_u8 = (mask_01 > 0.5).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Red contour (RGB: 255, 0, 0)
        cv2.drawContours(rgb, contours, -1, (255, 0, 0), 2)
        # Yellow bounding box per contour (RGB: 255, 255, 0)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(rgb, (x, y), (x + w, y + h), (255, 255, 0), 2)
    return rgb


def main() -> None:
    print("=== 1. Building Stage 18 Segmentation Manifests ===")
    build_segmentation_manifests()

    print("\n=== 2. Verifying 100% of Train / Val / Test Items ===")
    val_ds_ref = None
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(_PROJECT_ROOT, f"data/metadata/stage18/segmentation_{split}_manifest.csv"))
        ds = CBISDDSMSegmentationDataset(df, split_name=split, image_size=512, augment=False)
        if split == "val":
            val_ds_ref = ds

        empty_masks = []
        shape_errors = 0
        for i in range(len(ds)):
            img_t, mask_t, meta = ds[i]
            if tuple(img_t.shape) != (1, 512, 512) or tuple(mask_t.shape) != (1, 512, 512):
                shape_errors += 1
            if float(mask_t.sum()) <= 0.0:
                empty_masks.append(meta["view_identifier"])

        print(
            f"[{split.upper()}] checked={len(ds)} | shape_errors={shape_errors} | "
            f"non_empty_masks={len(ds) - len(empty_masks)} | empty_masks={len(empty_masks)}"
        )
        if empty_masks:
            print(f"  Empty mask view_identifiers (first 5): {empty_masks[:5]}")

    # Also verify train augmentation mode works cleanly on 8 items
    train_df = pd.read_csv(os.path.join(_PROJECT_ROOT, "data/metadata/stage18/segmentation_train_manifest.csv"))
    train_aug_ds = CBISDDSMSegmentationDataset(train_df.head(8), split_name="train", image_size=512, augment=True)
    for i in range(len(train_aug_ds)):
        img_t, mask_t, _ = train_aug_ds[i]
        assert tuple(img_t.shape) == (1, 512, 512) and tuple(mask_t.shape) == (1, 512, 512)
    print("[TRAIN AUG CHECK] 8/8 augmented samples passed [1, 512, 512] shape check.")

    print("\n=== 3. Generating 4x4 Validation Alignment Grid ===")
    out_dir = os.path.join(_PROJECT_ROOT, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, "stage18_mask_alignment_check.png")

    # Select 16 diverse validation views (include multi-lesion and both labels)
    val_df = val_ds_ref.df
    multi_idx = val_df[val_df["lesion_count"] > 1].index.tolist()[:4]
    benign_idx = val_df[(val_df["binary_label"] == 0) & (~val_df.index.isin(multi_idx))].index.tolist()[:6]
    malig_idx = val_df[(val_df["binary_label"] == 1) & (~val_df.index.isin(multi_idx))].index.tolist()[:6]
    chosen_indices = (multi_idx + benign_idx + malig_idx)[:16]

    fig, axes = plt.subplots(4, 4, figsize=(16, 16), dpi=150)
    for ax, idx in zip(axes.ravel(), chosen_indices):
        img_t, mask_t, meta = val_ds_ref[idx]
        vis = draw_contour_and_bbox(img_t.squeeze(0).numpy(), mask_t.squeeze(0).numpy())
        lbl_str = "MALIGNANT" if meta["binary_label"] == 1 else "BENIGN"
        ax.imshow(vis)
        ax.set_title(
            f"{meta['view_identifier']}\n{lbl_str} | lesions={meta['lesion_count']}",
            fontsize=9,
        )
        ax.axis("off")

    plt.suptitle("Stage 18: 512x512 Pixel-Aligned Ground-Truth ROI Mask Check (Val Split)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4x4 alignment grid to: {out_png}")


if __name__ == "__main__":
    main()
