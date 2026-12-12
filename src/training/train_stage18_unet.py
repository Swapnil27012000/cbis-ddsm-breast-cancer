"""Stage 18: Disk-Safe Training & Visual Verification for 512x512 Lesion U-Net."""

import argparse
import os
import sys
import time
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data.segmentation_dataset import CBISDDSMSegmentationDataset
from src.gpu.device import get_device
from src.models.stage18_unet import Stage18ResidualUNet, mask_to_lesion_overlays


class SoftDiceFocalLoss(nn.Module):
    """0.5 * BinaryFocalLoss(alpha=0.75, gamma=2.0) + 0.5 * SoftDiceLoss."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, smooth: float = 1e-5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        focal_loss = (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()

        probs = torch.sigmoid(logits_f)
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets_f, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets_f, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return 0.5 * focal_loss + 0.5 * dice_loss


def compute_batch_dice_iou(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-5
) -> Tuple[float, float]:
    """Compute mean sample-wise Dice Score and IoU."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    dims = (1, 2, 3)
    intersection = torch.sum(preds * targets, dim=dims)
    pred_sum = torch.sum(preds, dim=dims)
    targ_sum = torch.sum(targets, dim=dims)
    dice = (2.0 * intersection + smooth) / (pred_sum + targ_sum + smooth)
    iou = (intersection + smooth) / (pred_sum + targ_sum - intersection + smooth)
    return float(dice.sum().item()), float(iou.sum().item())


def save_val_prediction_grid(
    model: nn.Module,
    val_ds: CBISDDSMSegmentationDataset,
    device: torch.device,
    out_path: str,
    n_samples: int = 4,
) -> None:
    """Save 2x4 grid comparing Ground Truth vs Predicted Red Contour + Yellow Box."""
    model.eval()
    count = min(n_samples, len(val_ds))
    fig, axes = plt.subplots(2, count, figsize=(4 * count, 8), dpi=150)
    if count == 1:
        axes = np.expand_dims(axes, axis=1)

    with torch.no_grad():
        for col in range(count):
            img_t, mask_t, meta = val_ds[col]
            inp = img_t.unsqueeze(0).to(device)
            prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()

            img_np = img_t.squeeze(0).numpy()
            gt_np = mask_t.squeeze(0).numpy()

            gt_vis, _ = mask_to_lesion_overlays(img_np, gt_np, threshold=0.5, min_area=1, color_space="RGB")
            pred_vis, dets = mask_to_lesion_overlays(img_np, prob, threshold=0.5, min_area=25, color_space="RGB")

            axes[0, col].imshow(gt_vis)
            axes[0, col].set_title(f"GT: {meta['view_identifier']}", fontsize=9)
            axes[0, col].axis("off")

            axes[1, col].imshow(pred_vis)
            top_conf = dets[0]["confidence"] if dets else 0.0
            axes[1, col].set_title(f"Pred: {len(dets)} box(es) | conf={top_conf:.2f}", fontsize=9)
            axes[1, col].axis("off")

    plt.suptitle("Stage 18 U-Net: Ground Truth (Top) vs Predicted Lesion Overlay (Bottom)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved validation prediction overlay grid: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 18: Train Lightweight 512x512 Lesion U-Net")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on train/val samples for smoke test")
    parser.add_argument("--save-preds", action="store_true", help="Save 2x4 validation prediction grid")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    train_df = pd.read_csv(os.path.join(_PROJECT_ROOT, "data/metadata/stage18/segmentation_train_manifest.csv"))
    val_df = pd.read_csv(os.path.join(_PROJECT_ROOT, "data/metadata/stage18/segmentation_val_manifest.csv"))
    if args.limit is not None:
        train_df = train_df.head(args.limit).copy()
        val_df = val_df.head(args.limit).copy()

    train_ds = CBISDDSMSegmentationDataset(train_df, split_name="train", image_size=512, augment=True)
    val_ds = CBISDDSMSegmentationDataset(val_df, split_name="val", image_size=512, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = get_device(0)
    model = Stage18ResidualUNet(in_channels=1, num_classes=1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Model Params: {n_params:,} | Train: {len(train_ds)} | Val: {len(val_ds)} | Batch: {args.batch_size} x {args.grad_accum}")

    criterion = SoftDiceFocalLoss(alpha=0.75, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    ckpt_dir = os.path.join(_PROJECT_ROOT, "models/stage18")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, "best_lesion_unet.pt")
    history_csv_path = os.path.join(_PROJECT_ROOT, "outputs/stage18_training_history.csv")
    os.makedirs(os.path.dirname(history_csv_path), exist_ok=True)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_val_dice = -1.0
    history_rows = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum, tr_count = 0.0, 0
        optimizer.zero_grad()
        num_batches = len(train_loader)
        for step_idx, (imgs, masks, _) in enumerate(train_loader, start=1):
            imgs, masks = imgs.to(device), masks.to(device)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                scaler.scale(loss / args.grad_accum).backward()
                if step_idx % args.grad_accum == 0 or step_idx == num_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                logits = model(imgs)
                loss = criterion(logits, masks)
                (loss / args.grad_accum).backward()
                if step_idx % args.grad_accum == 0 or step_idx == num_batches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            bs = imgs.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_count += bs

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])

        model.eval()
        val_loss_sum, val_dice_sum, val_iou_sum, val_count = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = model(imgs)
                        loss = criterion(logits, masks)
                else:
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                d_sum, i_sum = compute_batch_dice_iou(logits, masks)
                bs = imgs.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_dice_sum += d_sum
                val_iou_sum += i_sum
                val_count += bs

        tr_loss = tr_loss_sum / max(tr_count, 1)
        val_loss = val_loss_sum / max(val_count, 1)
        val_dice = val_dice_sum / max(val_count, 1)
        val_iou = val_iou_sum / max(val_count, 1)
        dt = time.time() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if use_amp else 0.0

        print(
            f"Epoch [{epoch}/{args.epochs}] ({dt:.1f}s) | LR: {current_lr:.2e} | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | Val IoU: {val_iou:.4f} | Peak VRAM: {peak_mb:.1f} MB",
            flush=True,
        )

        history_rows.append(
            {
                "epoch": epoch,
                "duration_sec": round(dt, 2),
                "lr": current_lr,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_dice": round(val_dice, 5),
                "val_iou": round(val_iou, 5),
                "peak_vram_mb": round(peak_mb, 1),
            }
        )
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "val_dice": round(val_dice, 5),
                    "val_iou": round(val_iou, 5),
                    "val_loss": round(val_loss, 5),
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

    ckpt_mb = os.path.getsize(best_ckpt_path) / (1024**2) if os.path.exists(best_ckpt_path) else 0.0
    print(f"Best Checkpoint: {best_ckpt_path} ({ckpt_mb:.2f} MB) | Best Val Dice: {best_val_dice:.4f}")

    if args.save_preds:
        # Save 4x4 ground-truth alignment visual on up to 16 validation samples
        full_val_df = pd.read_csv(os.path.join(_PROJECT_ROOT, "data/metadata/stage18/segmentation_val_manifest.csv"))
        full_val_ds = CBISDDSMSegmentationDataset(full_val_df, split_name="val", image_size=512, augment=False)
        multi_idx = full_val_df[full_val_df["lesion_count"] > 1].index.tolist()[:4]
        benign_idx = full_val_df[(full_val_df["binary_label"] == 0) & (~full_val_df.index.isin(multi_idx))].index.tolist()[:6]
        malig_idx = full_val_df[(full_val_df["binary_label"] == 1) & (~full_val_df.index.isin(multi_idx))].index.tolist()[:6]
        chosen = (multi_idx + benign_idx + malig_idx)[:16]
        fig, axes = plt.subplots(4, 4, figsize=(16, 16), dpi=120)
        for ax, idx in zip(axes.ravel(), chosen):
            it, mt, meta = full_val_ds[idx]
            vis, _ = mask_to_lesion_overlays(it.squeeze(0).numpy(), mt.squeeze(0).numpy(), threshold=0.5, min_area=1, color_space="RGB")
            lbl = "MALIGNANT" if meta["binary_label"] == 1 else "BENIGN"
            ax.imshow(vis)
            ax.set_title(f"{meta['view_identifier']}\n{lbl} | lesions={meta['lesion_count']}", fontsize=9)
            ax.axis("off")
        plt.suptitle("Stage 18: 512x512 Pixel-Aligned Ground-Truth ROI Mask Check (16 Val Samples)", fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        align_out = os.path.join(_PROJECT_ROOT, "outputs/stage18_mask_alignment_check.png")
        os.makedirs(os.path.dirname(align_out), exist_ok=True)
        plt.savefig(align_out, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved 4x4 alignment visual: {align_out}")

        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        out_grid = os.path.join(_PROJECT_ROOT, "outputs/stage18_val_predictions.png")
        save_val_prediction_grid(model, val_ds, device, out_grid, n_samples=4)


if __name__ == "__main__":
    main()
