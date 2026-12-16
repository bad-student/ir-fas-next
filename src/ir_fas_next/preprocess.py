"""Lightweight IR preprocessing utilities (PyTorch- and ONNX-free)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def apply_foreground_clahe(
    ir_gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    fg_thresh: int = 5,
) -> np.ndarray:
    """Apply CLAHE safely on IR crops that may have pure-black masked borders."""
    if ir_gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {ir_gray.shape}")
    img_u8 = (
        ir_gray
        if ir_gray.dtype == np.uint8
        else np.clip(ir_gray, 0, 255).astype(np.uint8)
    )
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    fg_mask = img_u8 > fg_thresh
    if fg_mask.any() and not fg_mask.all():
        fg_fill = int(round(float(np.median(img_u8[fg_mask]))))
        filled = np.where(fg_mask, img_u8, np.uint8(fg_fill))
        enhanced = clahe.apply(filled)
        return np.where(fg_mask, enhanced, np.uint8(0))
    return clahe.apply(img_u8)


def preprocess_ir_image(
    ir_gray: np.ndarray,
    input_size: int = 128,
    use_clahe: bool = False,
) -> np.ndarray:
    """Resize and normalize a 2D uint8 grayscale IR image to float32 [1, H, W] in [-1, 1]."""
    if ir_gray.ndim == 3:
        ir_gray = cv2.cvtColor(ir_gray, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        ir_gray = apply_foreground_clahe(ir_gray)
    if ir_gray.shape[0] != input_size or ir_gray.shape[1] != input_size:
        interp = (
            cv2.INTER_AREA
            if ir_gray.shape[0] > input_size
            else cv2.INTER_LINEAR
        )
        ir_gray = cv2.resize(ir_gray, (input_size, input_size), interpolation=interp)
    arr = ir_gray.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [-1, 1]
    return arr[np.newaxis, :, :]
