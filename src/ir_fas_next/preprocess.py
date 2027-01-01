"""Minimal IR preprocessing (resize + normalize to [-1, 1])."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_ir_image(ir_gray: np.ndarray, input_size: int = 128) -> np.ndarray:
    """Resize and normalize a 2D uint8 grayscale IR image to float32 [1, H, W] in [-1, 1]."""
    if ir_gray.ndim == 3:
        ir_gray = cv2.cvtColor(ir_gray, cv2.COLOR_BGR2GRAY)
    if ir_gray.shape[0] != input_size or ir_gray.shape[1] != input_size:
        interp = cv2.INTER_AREA if ir_gray.shape[0] > input_size else cv2.INTER_LINEAR
        ir_gray = cv2.resize(ir_gray, (input_size, input_size), interpolation=interp)
    arr = ir_gray.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[np.newaxis, :, :]
