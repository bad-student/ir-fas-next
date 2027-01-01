"""Minimal single-modal IR dataset (only basic flip & mild affine augmentation)."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class IRSample:
    ir_path: str
    label: int  # 0 = Real (Bona Fide), 1 = Spoof (Attack)
    attack_type: str = "real"
    domain: str = "CeFA"
    rel_path: str = ""


def infer_domain(path_str: str) -> str:
    low = path_str.replace("\\", "/").lower()
    if "casia_surf" in low or ".rssdk" in low or "clkj_" in low:
        return "SURF"
    return "CeFA"


def load_unified_protocol(
    protocol_path: str | Path,
    data_root: str | Path,
) -> List[IRSample]:
    root = Path(data_root)
    samples: List[IRSample] = []
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            rel = parts[0]
            label = int(parts[1])
            attack_type = parts[2] if len(parts) >= 3 else ("real" if label == 0 else "unknown")
            full_path = rel if os.path.isabs(rel) else str(root / rel)
            samples.append(
                IRSample(
                    ir_path=full_path,
                    label=label,
                    attack_type=attack_type,
                    domain=infer_domain(rel),
                    rel_path=rel,
                )
            )
    return samples


def read_ir_grayscale(path: str) -> Optional[np.ndarray]:
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def _apply_basic_geom_aug(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    if random.random() < 0.5:
        angle = random.uniform(-10.0, 10.0)
        scale = random.uniform(0.92, 1.08)
        tx = random.uniform(-0.05, 0.05) * w
        ty = random.uniform(-0.05, 0.05) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(
            img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
    return img


class IRNextDataset(Dataset):
    """Simple IR image classification dataset returning (image, label, metadata)."""

    def __init__(
        self,
        samples: Sequence[IRSample],
        input_size: int = 128,
        is_train: bool = True,
        p_geom_aug: float = 0.5,
    ) -> None:
        self.samples = list(samples)
        self.input_size = int(input_size)
        self.is_train = bool(is_train)
        self.p_geom_aug = float(p_geom_aug)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        img = read_ir_grayscale(sample.ir_path)
        if img is None:
            img = np.zeros((self.input_size, self.input_size), dtype=np.uint8)
        if img.shape[0] != self.input_size or img.shape[1] != self.input_size:
            interp = cv2.INTER_AREA if img.shape[0] > self.input_size else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.input_size, self.input_size), interpolation=interp)

        if self.is_train and self.p_geom_aug > 0.0:
            if random.random() < self.p_geom_aug:
                img = _apply_basic_geom_aug(img)

        arr = (img.astype(np.float32) / 255.0 - 0.5) / 0.5  # [-1, 1]
        return {
            "image": torch.from_numpy(arr[np.newaxis, :, :]),
            "label": torch.tensor(int(sample.label), dtype=torch.long),
            "attack_type": sample.attack_type,
            "domain": sample.domain,
            "path": sample.ir_path,
        }


class SyntheticIRNextDataset(Dataset):
    """Fast synthetic dataset for --dry-run smoke testing."""

    def __init__(self, num_samples: int = 128, input_size: int = 128, seed: int = 42) -> None:
        self.num_samples = int(num_samples)
        self.input_size = int(input_size)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rng = np.random.default_rng(self.seed + idx)
        label = idx % 2
        base = rng.normal(0.0, 0.25, size=(1, self.input_size, self.input_size)).astype(np.float32)
        if label == 1:
            base[:, ::4, :] += 0.35
        return {
            "image": torch.from_numpy(np.clip(base, -1.0, 1.0)),
            "label": torch.tensor(label, dtype=torch.long),
            "attack_type": "real" if label == 0 else "01_e_s",
            "domain": "CeFA" if (idx // 2) % 2 == 0 else "SURF",
            "path": f"synthetic_{idx}.png",
        }
