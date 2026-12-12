"""Stage 18: Pixel-aligned PyTorch Dataset & DataLoader for 512x512 Lesion Segmentation."""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.datasets.stage14_dataloader import audit_dataset_splits_and_leakage, resolve_image_path


def _resolve_jpeg_disk_path(rel_path: str) -> str:
    """Resolve dataset/jpeg relative path across host and Docker."""
    rel_clean = str(rel_path).strip()
    for base in [
        os.path.join(_PROJECT_ROOT, "dataset", "jpeg"),
        "/app/dataset/jpeg",
        os.path.join("dataset", "jpeg"),
    ]:
        cand = os.path.join(base, rel_clean)
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join("dataset", "jpeg", rel_clean))


def get_segmentation_transforms(image_size: int = 512, is_train: bool = True) -> A.Compose:
    """Build synchronized Albumentations transforms for image + binary mask."""
    if is_train:
        return A.Compose(
            [
                A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_AREA),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.95, 1.05),
                    translate_percent=(-0.03, 0.03),
                    rotate=(-7, 7),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.5),
            ]
        )
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_AREA),
        ]
    )


class CBISDDSMSegmentationDataset(Dataset):
    """PyTorch Dataset returning pixel-aligned (image [1, H, W], mask [1, H, W], metadata)."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split_name: str = "train",
        image_size: int = 512,
        augment: bool = True,
        cache_dir: Optional[str] = None,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.split_name = split_name
        self.image_size = image_size
        self.is_train = (split_name == "train") and augment
        self.transform = get_segmentation_transforms(image_size=image_size, is_train=self.is_train)
        if cache_dir is None and image_size == 512:
            cache_dir = os.path.join(_PROJECT_ROOT, "data", "cache", "stage18_512")
        self.cache_dir = cache_dir
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.df.iloc[idx]
        view_id = str(row["view_identifier"])

        cached_ok = False
        if self.cache_dir:
            img_cache_p = os.path.join(self.cache_dir, f"{view_id}_img.png")
            mask_cache_p = os.path.join(self.cache_dir, f"{view_id}_mask.png")
            if os.path.exists(img_cache_p) and os.path.exists(mask_cache_p):
                img = cv2.imread(img_cache_p, cv2.IMREAD_GRAYSCALE)
                combined_mask = cv2.imread(mask_cache_p, cv2.IMREAD_GRAYSCALE)
                if img is not None and combined_mask is not None:
                    combined_mask = (combined_mask > 0).astype(np.uint8)
                    cached_ok = True

        if not cached_ok:
            # 1. Load Stage 5 baseline grayscale mammogram
            base_path = resolve_image_path(str(row["baseline_image_path"]))
            img = cv2.imread(base_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise IOError(f"Failed to read baseline mammogram: {base_path}")

            base_h, base_w = img.shape[:2]
            orig_h, orig_w = int(row["original_height"]), int(row["original_width"])

            # 2. Load and bitwise-OR all full-size ROI masks for this view_identifier
            mask_rels: List[str] = json.loads(str(row["mask_rel_paths"]))
            combined_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

            for rel in mask_rels:
                m_path = _resolve_jpeg_disk_path(rel)
                m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    raise IOError(f"Failed to read ROI mask: {m_path}")
                if m.shape[:2] != (orig_h, orig_w):
                    raise ValueError(
                        f"Mask shape {m.shape[:2]} != original {(orig_h, orig_w)} for {row['view_identifier']}"
                    )
                combined_mask = np.logical_or(combined_mask, m > 127).astype(np.uint8)

            # 3. Apply exact Stage 5 crop coordinates if crop_applied == True
            if bool(row["crop_applied"]):
                cx, cy = int(row["crop_x"]), int(row["crop_y"])
                cw, ch = int(row["crop_width"]), int(row["crop_height"])
                combined_mask = combined_mask[cy : cy + ch, cx : cx + cw]

            assert combined_mask.shape[:2] == (base_h, base_w), (
                f"Cropped mask shape {combined_mask.shape[:2]} != baseline {(base_h, base_w)} "
                f"for {row['view_identifier']}"
            )

            if self.cache_dir:
                img_r = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
                mask_r = cv2.resize(combined_mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(img_cache_p, img_r)
                cv2.imwrite(mask_cache_p, (mask_r > 0).astype(np.uint8) * 255)
                img = img_r
                combined_mask = (mask_r > 0).astype(np.uint8)

        # 4. Synchronized Albumentations resize (+ train-only augmentation)
        transformed = self.transform(image=img, mask=combined_mask)
        img_out = transformed["image"].astype(np.float32) / 255.0
        mask_out = (transformed["mask"] > 0).astype(np.float32)

        img_tensor = torch.from_numpy(img_out).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask_out).unsqueeze(0).float()

        meta = {
            "patient_id": str(row["patient_id"]),
            "view_identifier": str(row["view_identifier"]),
            "abnormality_categories": str(row["abnormality_categories"]),
            "binary_label": int(row["binary_label"]),
            "lesion_count": int(row["lesion_count"]),
            "baseline_image_path": str(row["baseline_image_path"]),
        }
        return img_tensor, mask_tensor, meta


def get_segmentation_dataloaders(
    manifest_dir: str = "data/metadata/stage18",
    image_size: int = 512,
    batch_size: int = 4,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Construct patient-isolated train/val/test segmentation DataLoaders."""
    m_dir = resolve_image_path(manifest_dir)
    train_df = pd.read_csv(os.path.join(m_dir, "segmentation_train_manifest.csv"))
    val_df = pd.read_csv(os.path.join(m_dir, "segmentation_val_manifest.csv"))
    test_df = pd.read_csv(os.path.join(m_dir, "segmentation_test_manifest.csv"))

    audit = audit_dataset_splits_and_leakage(train_df, val_df, test_df)
    if not audit["leakage_free"]:
        raise RuntimeError(f"Patient leakage detected: {audit}")

    train_ds = CBISDDSMSegmentationDataset(train_df, split_name="train", image_size=image_size, augment=True)
    val_ds = CBISDDSMSegmentationDataset(val_df, split_name="val", image_size=image_size, augment=False)
    test_ds = CBISDDSMSegmentationDataset(test_df, split_name="test", image_size=image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader, audit
