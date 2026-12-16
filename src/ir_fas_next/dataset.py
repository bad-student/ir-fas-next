"""Unified CASIA-SURF CeFA & CASIA-SURF IR dataset for IRCompactMILNet.

Core augmentations (Ablation A — clean, symmetric, shortcut-free):
  1. Same-domain Online Eye / Eye-Nose Cutout Synthesis on full-face print attacks
     with coupled cylindrical bending + shading & exact 16x16 spatial spoof mask.
  2. Symmetric Real-on-Real eye blending (label=0, patch_mask=0) using the exact same
     blending pipeline to eliminate pasting/seam shortcuts.
  3. Clean patch_valid supervision mask: ignores pure-black background corners and
     pre-cutout SURF training attacks (04_en_b / 05_enm_s / 06_enm_b) in loss_patch.
  4. Domain-matched CeFA -> SURF oval black-border & low-res degradation (equal for Real & Spoof).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ir_fas_next.preprocess import apply_foreground_clahe


@dataclass
class IRSample:
    ir_path: str
    label: int  # 0 = Real (Bona Fide), 1 = Spoof (Attack)
    attack_type: str = "real"
    domain: str = "CeFA"  # "CeFA" or "SURF"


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
                )
            )
    return samples


def read_ir_grayscale(path: str) -> Optional[np.ndarray]:
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def _apply_surf_border_mask(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * rng.uniform(0.46, 0.54))
    cy = int(h * rng.uniform(0.46, 0.54))
    ax = int(w * rng.uniform(0.36, 0.46))
    ay = int(h * rng.uniform(0.40, 0.49))
    cv2.ellipse(mask, (cx, cy), (ax, ay), rng.uniform(-12.0, 12.0), 0, 360, 255, -1)
    return np.where(mask > 0, img, np.uint8(0))


def _apply_lowres_degradation(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate low-resolution SURF IR crops (downscale + upscale), symmetric across Real/Spoof."""
    h, w = img.shape[:2]
    fg = img > 5
    scale_dim = rng.randint(36, 80)
    small = cv2.resize(img, (scale_dim, scale_dim), interpolation=cv2.INTER_AREA)
    up_interp = cv2.INTER_NEAREST if rng.random() < 0.35 else cv2.INTER_LINEAR
    out = cv2.resize(small, (w, h), interpolation=up_interp)
    return np.where(fg, out, np.uint8(0)) if not fg.all() else out


def _apply_cylindrical_bend(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle cylindrical paper bending (geometry foreshortening + coupled IR shading)."""
    h, w = img.shape[:2]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    y_norm = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    x0 = rng.uniform(-0.18, 0.18)
    dx = x_norm - x0

    # 1. Coupled horizontal cylindrical foreshortening + subtle vertical bow
    bend = rng.uniform(0.05, 0.14)
    x_src_norm = np.clip(x_norm + bend * dx * (dx * dx), -1.0, 1.0)
    map_x = np.broadcast_to(
        ((x_src_norm + 1.0) * 0.5 * (w - 1))[np.newaxis, :], (h, w)
    ).astype(np.float32)
    v_bow = rng.uniform(-0.03, 0.03)
    map_y = (
        ((y_norm[:, np.newaxis] + v_bow * (dx[np.newaxis, :] ** 2)) + 1.0) * 0.5 * (h - 1)
    ).astype(np.float32)
    warped = cv2.remap(
        img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    # 2. Coupled cylindrical IR Lambertian falloff (matching 02_e_b center_side_ratio ~ 1.15-1.25)
    shade_strength = rng.uniform(0.18, 0.36)
    cyl_shade = np.clip(1.0 - shade_strength * (dx * dx), 0.50, 1.08)
    fg = warped > 5
    shaded = np.clip(warped.astype(np.float32) * cyl_shade[np.newaxis, :], 0.0, 255.0).astype(np.uint8)
    return np.where(fg, shaded, np.uint8(0)) if not fg.all() else shaded


def _apply_ir_illumination(img: np.ndarray, rng: random.Random) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    fg = img > 3
    x = np.clip((x ** rng.uniform(0.75, 1.35)) * rng.uniform(0.80, 1.25) + rng.uniform(-0.08, 0.08), 0.0, 1.0)
    if rng.random() < 0.5:
        sigma = rng.uniform(0.005, 0.025)
        x = np.clip(x + np.random.normal(0.0, sigma, size=x.shape).astype(np.float32), 0.0, 1.0)
    out = (x * 255.0).astype(np.uint8)
    return np.where(fg, out, np.uint8(0)) if not fg.all() else out


def _apply_geom_aug(
    img: np.ndarray, patch_mask: np.ndarray, rng: random.Random
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        patch_mask = cv2.flip(patch_mask, 1)
    if rng.random() < 0.7:
        angle = rng.uniform(-12.0, 12.0)
        scale = rng.uniform(0.90, 1.10)
        tx = rng.uniform(-0.06, 0.06) * w
        ty = rng.uniform(-0.06, 0.06) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(
            img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        mh, mw = patch_mask.shape[:2]
        Mm = cv2.getRotationMatrix2D((mw * 0.5, mh * 0.5), angle, scale)
        Mm[0, 2] += tx * (mw / w)
        Mm[1, 2] += ty * (mh / h)
        patch_mask = cv2.warpAffine(
            patch_mask, Mm, (mw, mh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
        )
    return img, patch_mask


def _synthesize_partial_cutout(
    base_img: np.ndarray,
    real_img: np.ndarray,
    rng: random.Random,
    patch_grid: int = 16,
    is_spoof: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize eye / eye-nose cutout on paper (is_spoof=True) or symmetric Real-on-Real (is_spoof=False).

    Identical cutout geometry, local periocular brightness matching, and feathering are used for
    both spoof paper and real-on-real negatives so blending artifacts cannot act as spoof shortcuts.
    """
    h, w = base_img.shape[:2]
    real_resized = cv2.resize(real_img, (w, h), interpolation=cv2.INTER_LINEAR)

    # Only bend the paper substrate for spoof prints (60% curved, 40% natural curvature)
    if is_spoof and rng.random() < 0.60:
        host = _apply_cylindrical_bend(base_img, rng)
    else:
        host = base_img

    cutout_real_mask = np.zeros((h, w), dtype=np.float32)
    r = rng.random()
    if r < 0.45:
        # Narrow eye slits matching real 02_e_b missed samples
        y_eye = int(h * rng.uniform(0.32, 0.42))
        rx = int(w * rng.uniform(0.08, 0.13))
        ry = int(h * rng.uniform(0.035, 0.065))
        cv2.ellipse(cutout_real_mask, (int(w * rng.uniform(0.31, 0.37)), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
        cv2.ellipse(cutout_real_mask, (int(w * rng.uniform(0.63, 0.69)), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
    elif r < 0.75:
        # Medium eye ovals (01_e_s / 02_e_b)
        y_eye = int(h * rng.uniform(0.32, 0.42))
        rx = int(w * rng.uniform(0.09, 0.14))
        ry = int(h * rng.uniform(0.06, 0.10))
        cv2.ellipse(cutout_real_mask, (int(w * rng.uniform(0.31, 0.37)), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
        cv2.ellipse(cutout_real_mask, (int(w * rng.uniform(0.63, 0.69)), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
    elif r < 0.90:
        # Eyes + nose (03_en_s)
        y_eye = int(h * rng.uniform(0.32, 0.41))
        rx = int(w * rng.uniform(0.09, 0.14))
        ry = int(h * rng.uniform(0.055, 0.095))
        cv2.ellipse(cutout_real_mask, (int(w * 0.34), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
        cv2.ellipse(cutout_real_mask, (int(w * 0.66), y_eye), (rx, ry), 0, 0, 360, 1.0, -1)
        cv2.ellipse(
            cutout_real_mask,
            (int(w * 0.50), int(h * rng.uniform(0.50, 0.58))),
            (int(w * rng.uniform(0.07, 0.11)), int(h * rng.uniform(0.09, 0.14))),
            0, 0, 360, 1.0, -1,
        )
    else:
        # Continuous horizontal eye strip
        y1, y2 = int(h * rng.uniform(0.30, 0.36)), int(h * rng.uniform(0.41, 0.48))
        x1, x2 = int(w * rng.uniform(0.20, 0.28)), int(w * rng.uniform(0.72, 0.80))
        cutout_real_mask[y1:y2, x1:x2] = 1.0

    # Local periocular ring brightness matching (identical distribution for spoof & real-on-real)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    cut_bin = (cutout_real_mask > 0.5).astype(np.uint8)
    ring = (cv2.dilate(cut_bin, dil_k) > 0) & (cut_bin == 0) & (host > 5)
    eye_fg = (cut_bin > 0) & (real_resized > 5)
    if ring.any() and eye_fg.any():
        recess = rng.uniform(0.86, 1.04)
        gain = np.clip(
            (float(np.mean(host[ring])) / max(float(np.mean(real_resized[eye_fg])), 1.0)) * recess,
            0.60,
            1.45,
        )
        real_adj = np.clip(real_resized.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    else:
        fg_h = host > 5
        fg_r = real_resized > 5
        if fg_h.any() and fg_r.any():
            gain = np.clip(float(np.mean(host[fg_h])) / max(float(np.mean(real_resized[fg_r])), 1.0), 0.75, 1.30)
            real_adj = np.clip(real_resized.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
        else:
            real_adj = real_resized

    # Mix crisp scissors-cut (k=3) and light feathering (k=5); identical for spoof & real-on-real
    if rng.random() < 0.5:
        soft_mask = cv2.GaussianBlur(cutout_real_mask, (3, 3), 0.7)
    else:
        soft_mask = cv2.GaussianBlur(cutout_real_mask, (5, 5), 1.2)

    comp = soft_mask * real_adj.astype(np.float32) + (1.0 - soft_mask) * host.astype(np.float32)
    comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)

    if is_spoof:
        patch_spoof_mask = cv2.resize(1.0 - cutout_real_mask, (patch_grid, patch_grid), interpolation=cv2.INTER_AREA)
        patch_spoof_mask = (patch_spoof_mask >= 0.5).astype(np.float32)
    else:
        patch_spoof_mask = np.zeros((patch_grid, patch_grid), dtype=np.float32)
    return comp_u8, patch_spoof_mask


class IRNextDataset(Dataset):
    """Unified single-modal IR FAS dataset for IRCompactMILNet."""

    def __init__(
        self,
        samples: Sequence[IRSample],
        input_size: int = 128,
        patch_grid: int = 16,
        is_train: bool = True,
        use_clahe: bool = False,
        p_ir_illum: float = 0.70,
        p_geom_aug: float = 0.50,
        p_surf_border_mask: float = 0.45,
        p_cutout_synth: float = 0.35,
        p_real_self_blend: float = 0.15,
        p_lowres_aug: float = 0.25,
    ) -> None:
        self.samples = list(samples)
        self.input_size = int(input_size)
        self.patch_grid = int(patch_grid)
        self.is_train = bool(is_train)
        self.use_clahe = bool(use_clahe)
        self.p_ir_illum = float(p_ir_illum)
        self.p_geom_aug = float(p_geom_aug)
        self.p_surf_border_mask = float(p_surf_border_mask)
        self.p_cutout_synth = float(p_cutout_synth)
        self.p_real_self_blend = float(p_real_self_blend)
        self.p_lowres_aug = float(p_lowres_aug)

        self._real_indices = [i for i, s in enumerate(self.samples) if s.label == 0]
        self._real_indices_by_domain: Dict[str, List[int]] = {}
        for i, s in enumerate(self.samples):
            if s.label == 0:
                self._real_indices_by_domain.setdefault(s.domain, []).append(i)

    def _pick_same_domain_real(self, domain: str, exclude_idx: int, rng: random.Random) -> Optional[np.ndarray]:
        pool = self._real_indices_by_domain.get(domain) or self._real_indices
        if not pool:
            return None
        if len(pool) == 1:
            return read_ir_grayscale(self.samples[pool[0]].ir_path)
        for _ in range(4):
            cand = rng.choice(pool)
            if cand != exclude_idx:
                return read_ir_grayscale(self.samples[cand].ir_path)
        return read_ir_grayscale(self.samples[rng.choice(pool)].ir_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        img = read_ir_grayscale(sample.ir_path)
        if img is None:
            img = np.zeros((self.input_size, self.input_size), dtype=np.uint8)
        if self.use_clahe:
            img = apply_foreground_clahe(img)
        if img.shape[0] != self.input_size or img.shape[1] != self.input_size:
            interp = cv2.INTER_AREA if img.shape[0] > self.input_size else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.input_size, self.input_size), interpolation=interp)

        label = int(sample.label)
        is_pre_cutout_attack = label == 1 and sample.attack_type.startswith("0")
        patch_mask = np.full(
            (self.patch_grid, self.patch_grid),
            fill_value=1.0 if label == 1 else 0.0,
            dtype=np.float32,
        )

        if self.is_train:
            rng = random.Random()
            # 1. Full-face print attacks -> same-domain cutout synthesis with cylindrical bend
            if (
                label == 1
                and ("print" in sample.attack_type)
                and (not is_pre_cutout_attack)
                and rng.random() < self.p_cutout_synth
            ):
                real_img = self._pick_same_domain_real(sample.domain, idx, rng)
                if real_img is not None:
                    img, patch_mask = _synthesize_partial_cutout(
                        img, real_img, rng, self.patch_grid, is_spoof=True
                    )
            # 2. Symmetric Real-on-Real eye blending -> neutralizes pasting/seam shortcuts
            elif label == 0 and rng.random() < self.p_real_self_blend:
                real_img = self._pick_same_domain_real(sample.domain, idx, rng)
                if real_img is not None:
                    img, patch_mask = _synthesize_partial_cutout(
                        img, real_img, rng, self.patch_grid, is_spoof=False
                    )

            # 3. Domain-symmetric CeFA -> SURF low-res & oval black-border simulation (equal for Real & Spoof)
            if sample.domain == "CeFA" and rng.random() < self.p_lowres_aug:
                img = _apply_lowres_degradation(img, rng)
            if sample.domain == "CeFA" and rng.random() < self.p_surf_border_mask:
                img = _apply_surf_border_mask(img, rng)
            if rng.random() < self.p_ir_illum:
                img = _apply_ir_illumination(img, rng)
            if rng.random() < self.p_geom_aug:
                img, patch_mask = _apply_geom_aug(img, patch_mask, rng)

        # Clean patch_valid mask: exclude pre-cutout SURF attacks (04/05/06) and pure-black background corners
        if is_pre_cutout_attack:
            patch_valid = np.zeros((self.patch_grid, self.patch_grid), dtype=np.float32)
        else:
            fg16 = cv2.resize((img > 5).astype(np.float32), (self.patch_grid, self.patch_grid), interpolation=cv2.INTER_AREA)
            patch_valid = (fg16 >= 0.35).astype(np.float32)

        arr = (img.astype(np.float32) / 255.0 - 0.5) / 0.5
        return {
            "image": torch.from_numpy(arr[np.newaxis, :, :]),
            "label": torch.tensor(label, dtype=torch.long),
            "patch_mask": torch.from_numpy(patch_mask[np.newaxis, :, :]),
            "patch_valid": torch.from_numpy(patch_valid[np.newaxis, :, :]),
            "attack_type": sample.attack_type,
            "domain": sample.domain,
            "path": sample.ir_path,
        }


class SyntheticIRNextDataset(Dataset):
    """Fast synthetic dataset for --dry-run smoke testing."""

    def __init__(
        self,
        num_samples: int = 128,
        input_size: int = 128,
        patch_grid: int = 16,
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.input_size = int(input_size)
        self.patch_grid = int(patch_grid)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rng = np.random.default_rng(self.seed + idx)
        label = idx % 2
        base = rng.normal(0.0, 0.25, size=(1, self.input_size, self.input_size)).astype(np.float32)
        if label == 1:
            base[:, ::4, :] += 0.35
        patch_mask = np.full(
            (1, self.patch_grid, self.patch_grid),
            fill_value=1.0 if label == 1 else 0.0,
            dtype=np.float32,
        )
        patch_valid = np.ones((1, self.patch_grid, self.patch_grid), dtype=np.float32)
        return {
            "image": torch.from_numpy(np.clip(base, -1.0, 1.0)),
            "label": torch.tensor(label, dtype=torch.long),
            "patch_mask": torch.from_numpy(patch_mask),
            "patch_valid": torch.from_numpy(patch_valid),
            "attack_type": "real" if label == 0 else "01_e_s",
            "domain": "CeFA" if (idx // 2) % 2 == 0 else "SURF",
            "path": f"synthetic_{idx}.png",
        }
