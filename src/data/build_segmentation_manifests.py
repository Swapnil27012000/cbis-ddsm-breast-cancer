"""Stage 18: Build zero-leakage view-level lesion segmentation manifests.

Joins Stage 13 patient-isolated splits, Stage 2 resolved JPEG inventory/mappings,
and Stage 5 baseline crop coordinates to produce one row per physical mammogram
(`view_identifier`) with pixel-aligned full-size binary ROI mask paths.
"""

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.datasets.stage14_dataloader import audit_dataset_splits_and_leakage, resolve_image_path


def _resolve_jpeg_path(rel_path: str) -> str:
    """Resolve a dataset/jpeg relative path across host and Docker."""
    if not rel_path or pd.isna(rel_path):
        return ""
    rel_clean = str(rel_path).strip()
    candidates = [
        os.path.join(_PROJECT_ROOT, "dataset", "jpeg", rel_clean),
        os.path.join("/app/dataset/jpeg", rel_clean),
        os.path.join("dataset", "jpeg", rel_clean),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return ""


def build_segmentation_manifests(
    stage13_dir: str = "data/metadata/stage13",
    stage2_dir: str = "data/metadata/stage2",
    stage5_meta_path: str = "data/metadata/stage5/baseline_preprocessing_metadata.csv",
    output_dir: str = "data/metadata/stage18",
) -> Dict[str, Any]:
    """Build segmentation_{train,val,test}_manifest.csv preserving Stage 13 patient isolation."""
    s13_abs = resolve_image_path(stage13_dir)
    s2_abs = resolve_image_path(stage2_dir)
    s5_abs = resolve_image_path(stage5_meta_path)
    out_abs = os.path.join(_PROJECT_ROOT, output_dir)
    os.makedirs(out_abs, exist_ok=True)

    inv_df = pd.read_csv(os.path.join(s2_abs, "CBIS_DDSM_image_inventory.csv"))
    dim_map: Dict[str, Tuple[int, int]] = dict(
        zip(inv_df["relative_image_path"], zip(inv_df["width"], inv_df["height"]))
    )

    ref_df = pd.read_csv(os.path.join(s2_abs, "CBIS_DDSM_reference_mapping.csv"))
    ref_key = ref_df[
        ["source_csv", "row_number", "original_resolved_path", "cropped_resolved_path", "roi_mask_resolved_path"]
    ].rename(
        columns={
            "row_number": "csv_row_number",
            "original_resolved_path": "ref_original_resolved_path",
        }
    )

    bmeta_df = pd.read_csv(s5_abs)
    crop_cols = [
        "baseline_image_path",
        "original_width",
        "original_height",
        "crop_applied",
        "crop_x",
        "crop_y",
        "crop_width",
        "crop_height",
    ]
    bmeta_key = bmeta_df[crop_cols].drop_duplicates(subset=["baseline_image_path"])

    split_dfs: Dict[str, pd.DataFrame] = {}
    summary: Dict[str, Any] = {}

    for split in ["train", "val", "test"]:
        s13_path = os.path.join(s13_abs, f"classification_{split}_manifest.csv")
        df = pd.read_csv(s13_path)
        raw_records = len(df)

        merged = df.merge(ref_key, on=["source_csv", "csv_row_number"], how="left")
        merged = merged.merge(bmeta_key, on="baseline_image_path", how="left")

        valid_rows: List[Dict[str, Any]] = []
        dropped_no_full_mask = 0
        dropped_missing_disk = 0

        for _, row in merged.iterrows():
            orig_w = int(row["original_width"])
            orig_h = int(row["original_height"])
            target_dim = (orig_w, orig_h)

            roi_rel = str(row.get("roi_mask_resolved_path", ""))
            crop_rel = str(row.get("cropped_resolved_path", ""))

            chosen_rel = ""
            if dim_map.get(roi_rel) == target_dim:
                chosen_rel = roi_rel
            elif dim_map.get(crop_rel) == target_dim:
                chosen_rel = crop_rel
            else:
                dropped_no_full_mask += 1
                continue

            mask_disk_path = _resolve_jpeg_path(chosen_rel)
            base_disk_path = resolve_image_path(str(row["baseline_image_path"]))
            if not mask_disk_path or not os.path.exists(base_disk_path):
                dropped_missing_disk += 1
                continue

            valid_rows.append(
                {
                    "patient_id": str(row["patient_id"]),
                    "view_identifier": str(row["view_identifier"]),
                    "case_key": str(row["case_key"]),
                    "abnormality_category": str(row["abnormality_category"]),
                    "pathology": str(row["pathology"]),
                    "binary_label": int(row["binary_label"]),
                    "baseline_image_path": str(row["baseline_image_path"]),
                    "baseline_width": int(row["baseline_width"]),
                    "baseline_height": int(row["baseline_height"]),
                    "original_width": orig_w,
                    "original_height": orig_h,
                    "crop_applied": bool(row["crop_applied"]),
                    "crop_x": int(row["crop_x"]),
                    "crop_y": int(row["crop_y"]),
                    "crop_width": int(row["crop_width"]),
                    "crop_height": int(row["crop_height"]),
                    "mask_rel_path": chosen_rel,
                    "is_primary_view_record": bool(row.get("is_primary_view_record", True)),
                }
            )

        valid_df = pd.DataFrame(valid_rows)

        # Group by physical view_identifier (prefer primary view row for baseline_image_path/crop)
        grouped_rows: List[Dict[str, Any]] = []
        for view_id, grp in valid_df.groupby("view_identifier", sort=False):
            grp_sorted = grp.sort_values(by="is_primary_view_record", ascending=False)
            primary = grp_sorted.iloc[0]
            mask_paths = list(dict.fromkeys(grp_sorted["mask_rel_path"].tolist()))
            max_label = int(grp_sorted["binary_label"].max())
            categories = ",".join(sorted(grp_sorted["abnormality_category"].unique()))

            grouped_rows.append(
                {
                    "patient_id": primary["patient_id"],
                    "view_identifier": view_id,
                    "case_keys": json.dumps(grp_sorted["case_key"].tolist()),
                    "abnormality_categories": categories,
                    "binary_label": max_label,
                    "lesion_count": len(mask_paths),
                    "baseline_image_path": primary["baseline_image_path"],
                    "baseline_width": int(primary["baseline_width"]),
                    "baseline_height": int(primary["baseline_height"]),
                    "original_width": int(primary["original_width"]),
                    "original_height": int(primary["original_height"]),
                    "crop_applied": bool(primary["crop_applied"]),
                    "crop_x": int(primary["crop_x"]),
                    "crop_y": int(primary["crop_y"]),
                    "crop_width": int(primary["crop_width"]),
                    "crop_height": int(primary["crop_height"]),
                    "mask_rel_paths": json.dumps(mask_paths),
                    "assigned_split": split,
                }
            )

        out_df = pd.DataFrame(grouped_rows)
        out_path = os.path.join(out_abs, f"segmentation_{split}_manifest.csv")
        out_df.to_csv(out_path, index=False)
        split_dfs[split] = out_df

        summary[split] = {
            "raw_records": raw_records,
            "dropped_no_full_mask": dropped_no_full_mask,
            "dropped_missing_disk": dropped_missing_disk,
            "valid_records": len(valid_df),
            "unique_views": len(out_df),
            "multi_lesion_views": int((out_df["lesion_count"] > 1).sum()),
            "unique_patients": int(out_df["patient_id"].nunique()),
            "manifest_path": out_path,
        }
        print(
            f"[{split.upper()}] raw={raw_records} | dropped_no_full_mask={dropped_no_full_mask} | "
            f"dropped_missing_disk={dropped_missing_disk} | valid_records={len(valid_df)} | "
            f"unique_views={len(out_df)} (multi_lesion={summary[split]['multi_lesion_views']}) | "
            f"patients={summary[split]['unique_patients']}"
        )

    audit = audit_dataset_splits_and_leakage(split_dfs["train"], split_dfs["val"], split_dfs["test"])
    if not audit["leakage_free"]:
        raise RuntimeError(f"Patient leakage detected in segmentation splits: {audit}")
    print(f"[AUDIT] Zero patient leakage verified: {audit['leakage_free']}")
    return {"summary": summary, "leakage_audit": audit}


if __name__ == "__main__":
    build_segmentation_manifests()
