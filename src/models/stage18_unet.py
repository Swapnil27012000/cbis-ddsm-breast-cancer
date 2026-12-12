"""Stage 18: Lightweight 512x512 Residual U-Net for Mammogram Lesion Segmentation.

Designed for 4 GB VRAM (RTX 2050) and compact checkpoint storage (< 12 MB).
Includes OpenCV post-processing (`mask_to_lesion_overlays`) to render crisp
red lesion contours and yellow bounding boxes onto mammograms.
"""

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Two 3x3 Conv-BN-SiLU layers with a 1x1 residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class Stage18ResidualUNet(nn.Module):
    """Compact 4-stage Residual U-Net for 1-channel 512x512 lesion segmentation."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        base_channels: Tuple[int, int, int, int] = (24, 48, 96, 192),
        bottleneck_channels: int = 256,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_channels
        self.pool = nn.MaxPool2d(2, 2)

        # Encoder
        self.enc1 = ResConvBlock(in_channels, c1)
        self.enc2 = ResConvBlock(c1, c2)
        self.enc3 = ResConvBlock(c2, c3)
        self.enc4 = ResConvBlock(c3, c4)

        # Bottleneck
        self.bottleneck = ResConvBlock(c4, bottleneck_channels)

        # Decoder
        self.up4 = nn.ConvTranspose2d(bottleneck_channels, c4, kernel_size=2, stride=2)
        self.dec4 = ResConvBlock(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResConvBlock(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResConvBlock(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def mask_to_lesion_overlays(
    image_gray: np.ndarray,
    prob_mask: np.ndarray,
    threshold: float = 0.5,
    min_area: int = 25,
    color_space: str = "RGB",
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Draw red lesion contours and yellow bounding boxes onto a mammogram.

    Args:
        image_gray: 2D grayscale image (uint8 [0, 255] or float [0, 1]).
        prob_mask: 2D probability mask [0, 1] matching image_gray spatial shape.
        threshold: Binarization threshold for prob_mask.
        min_area: Minimum contour pixel area to retain (filters noise).
        color_space: 'RGB' (matplotlib/Streamlit) or 'BGR' (OpenCV imwrite).

    Returns:
        (annotated_image, detections) where each detection has bbox, area, confidence.
    """
    if image_gray.dtype != np.uint8:
        img_u8 = np.clip(image_gray * 255.0, 0, 255).astype(np.uint8)
    else:
        img_u8 = image_gray

    if prob_mask.shape[:2] != img_u8.shape[:2]:
        prob_resized = cv2.resize(prob_mask.astype(np.float32), (img_u8.shape[1], img_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        prob_resized = prob_mask.astype(np.float32)

    if color_space.upper() == "BGR":
        canvas = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
        red_color = (0, 0, 255)
        yellow_color = (0, 255, 255)
    else:
        canvas = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
        red_color = (255, 0, 0)
        yellow_color = (255, 255, 0)

    binary = (prob_resized >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections: List[Dict[str, Any]] = []
    valid_contours = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # Mean & max probability inside the contour mask
        cnt_mask = np.zeros_like(binary)
        cv2.drawContours(cnt_mask, [cnt], -1, 1, thickness=-1)
        probs_in_cnt = prob_resized[cnt_mask == 1]
        mean_conf = float(np.mean(probs_in_cnt)) if probs_in_cnt.size > 0 else float(threshold)
        max_conf = float(np.max(probs_in_cnt)) if probs_in_cnt.size > 0 else float(threshold)

        valid_contours.append(cnt)
        detections.append(
            {
                "bbox": [int(x), int(y), int(w), int(h)],
                "area": int(round(area)),
                "confidence": round(mean_conf, 4),
                "max_confidence": round(max_conf, 4),
            }
        )

    if valid_contours:
        cv2.drawContours(canvas, valid_contours, -1, red_color, 2)
        for det in detections:
            x, y, w, h = det["bbox"]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), yellow_color, 2)

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return canvas, detections
