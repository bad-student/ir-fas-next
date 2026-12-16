"""Training script for IR-FAS-Next (IRSpecGeoNet).

Usage:
    # Fast smoke test:
    python scripts/train.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run

    # Full unified training (CeFA + SURF via symlinked ./datasets & ./protocols):
    python scripts/train.py \
        --config configs/specgeo_default.json \
        --data-root ./datasets \
        --train-protocol ./protocols/stage_a_train.txt \
        --val-protocol ./protocols/stage_a_val.txt \
        --output-dir ./output/specgeo_v1 \
        --amp --balanced-sampler
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.config import IRNextConfig
from ir_fas_next.dataset import (
    IRNextDataset,
    IRSample,
    SyntheticIRNextDataset,
    load_unified_protocol,
)
from ir_fas_next.losses import IRCompactLoss
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.model import build_ir_next_model, summarize_edge_budget


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_balanced_sampler(
    samples: List[IRSample], epoch_samples: Optional[int] = None
) -> WeightedRandomSampler:
    """Square-root damped domain/attack sampler to prevent small-bucket memorization."""
    buckets = [f"{s.domain}:{s.label}:{s.attack_type}" for s in samples]
    counts = Counter(buckets)
    # Use 1 / sqrt(count) within real & spoof pools so small SURF buckets are not over-repeated 4x/epoch
    real_sum = sum(math.sqrt(c) for b, c in counts.items() if ":0:" in b)
    spoof_sum = sum(math.sqrt(c) for b, c in counts.items() if ":1:" in b)
    weights = []
    for b in buckets:
        c = counts[b]
        if ":0:" in b:
            w = (0.5 * math.sqrt(c) / max(real_sum, 1.0)) / c
        else:
            w = (0.5 * math.sqrt(c) / max(spoof_sum, 1.0)) / c
        weights.append(w)
    num_draw = min(len(samples), int(epoch_samples)) if epoch_samples else len(samples)
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_draw,
        replacement=True,
    )


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    all_attacks: List[str] = []
    all_domains: List[str] = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        logits = model(imgs)
        if isinstance(logits, dict):
            logits = logits["logits"]
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.extend(batch["label"].numpy().tolist())
        all_attacks.extend(list(batch["attack_type"]))
        all_domains.extend(list(batch["domain"]))

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    shifted = logits_np - np.max(logits_np, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    real_scores = probs[:, 0]

    metrics = compute_iso_metrics(
        labels_np,
        real_scores,
        threshold=None,
        attack_types=all_attacks,
        domains=all_domains,
    )
    return metrics, logits_np, labels_np


def fit_temperature(logits_np: np.ndarray, labels_np: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on validation logits by minimizing NLL."""
    logits_t = torch.from_numpy(logits_np).float()
    labels_t = torch.from_numpy(labels_np).long()
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.1, 10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.1, 10.0).item())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train IRSpecGeoNet (IR-FAS-Next)")
    p.add_argument("--config", type=str, default="configs/specgeo_default.json")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--train-protocol", type=str, default="./protocols/stage_a_train.txt")
    p.add_argument("--val-protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--output-dir", type=str, default="./output/specgeo_run")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--balanced-sampler", action="store_true")
    p.add_argument("--epoch-samples", type=int, default=120000, help="Max samples per epoch when using balanced sampler")
    p.add_argument("--dry-run", action="store_true", help="Fast synthetic smoke test")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    cfg = IRNextConfig.from_json(cfg_path) if cfg_path.is_file() else IRNextConfig()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr

    seed_everything(cfg.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "resolved_config.json")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"[IR-FAS-Next] Device: {device} | Arch: {cfg.arch} | width_mult={cfg.width_mult}")

    if args.dry_run:
        train_ds = SyntheticIRNextDataset(num_samples=96, input_size=cfg.input_size, seed=cfg.seed)
        val_ds = SyntheticIRNextDataset(num_samples=48, input_size=cfg.input_size, seed=cfg.seed + 1)
        train_sampler = None
        workers = 0
    else:
        train_samples = load_unified_protocol(args.train_protocol, args.data_root)
        val_samples = load_unified_protocol(args.val_protocol, args.data_root)
        print(f"[Data] Train: {len(train_samples)} | Val: {len(val_samples)}")
        train_ds = IRNextDataset(
            train_samples,
            input_size=cfg.input_size,
            is_train=True,
            use_clahe=cfg.use_clahe,
            p_ir_illum=cfg.p_ir_illum,
            p_geom_aug=cfg.p_geom_aug,
            p_surf_border_mask=cfg.p_surf_border_mask,
            p_cutout_synth=cfg.p_cutout_synth,
            p_real_self_blend=cfg.p_real_self_blend,
            p_lowres_aug=cfg.p_lowres_aug,
        )
        val_ds = IRNextDataset(
            val_samples,
            input_size=cfg.input_size,
            is_train=False,
            use_clahe=cfg.use_clahe,
        )
        train_sampler = (
            build_balanced_sampler(train_samples, epoch_samples=args.epoch_samples)
            if args.balanced_sampler
            else None
        )
        workers = args.num_workers

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= cfg.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_ir_next_model(
        arch=cfg.arch,
        num_channels=cfg.num_channels,
        num_classes=cfg.num_classes,
        width_mult=cfg.width_mult,
        cdc_theta=cfg.cdc_theta,
        mixstyle_p=cfg.mixstyle_p,
        mixstyle_alpha=cfg.mixstyle_alpha,
        mil_fusion_weight=cfg.mil_fusion_weight,
        mil_max_weight=cfg.mil_max_weight,
        dropout_prob=cfg.dropout,
        local_mil_decoupled=cfg.local_mil_decoupled,
    ).to(device)

    deploy_preview = model.get_deploy_model()
    budget = summarize_edge_budget(deploy_preview, input_size=cfg.input_size)
    print(
        f"[Budget] Deploy Params: {budget['params_M']:.3f}M | "
        f"Deploy MACs: {budget['macs_M']:.1f}M"
    )

    criterion = IRCompactLoss(
        lambda_cls=cfg.lambda_cls,
        lambda_mil=cfg.lambda_mil,
        label_smoothing=cfg.label_smoothing,
        bce_smoothing=cfg.bce_smoothing,
        spoof_class_weight=cfg.spoof_class_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, cfg.warmup_epochs))
        progress = (epoch_idx - cfg.warmup_epochs) / float(
            max(1, cfg.epochs - cfg.warmup_epochs)
        )
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = bool(args.amp and device.type == "cuda")
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    best_score = -1.0
    best_logits: Optional[np.ndarray] = None
    best_labels: Optional[np.ndarray] = None
    history: List[Dict[str, object]] = []

    for epoch in range(cfg.epochs):
        t0 = time.perf_counter()
        model.train()
        running: Dict[str, float] = {}
        steps = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            patch_mask = batch["patch_mask"].to(device, non_blocking=True)
            patch_valid = batch.get("patch_valid")
            if patch_valid is not None:
                patch_valid = patch_valid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = (
                torch.amp.autocast("cuda", enabled=use_amp)
                if hasattr(torch.amp, "autocast")
                else torch.cuda.amp.autocast(enabled=use_amp)
            )
            with autocast_ctx:
                outputs = model(imgs, return_details=True)
                loss, stats = criterion(
                    outputs,
                    labels,
                    patch_spoof_mask=patch_mask,
                    patch_valid_mask=patch_valid,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
            steps += 1

        scheduler.step()
        avg_train = {k: v / max(1, steps) for k, v in running.items()}

        eval_target = ema.ema if ema is not None else model
        val_metrics, val_logits, val_labels = evaluate_model(eval_target, val_loader, device)
        sel_score = 0.5 * float(val_metrics["roc_auc"]) + 0.5 * (1.0 - float(val_metrics["acer"]))
        dt = time.perf_counter() - t0

        record = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": avg_train,
            "val_roc_auc": val_metrics["roc_auc"],
            "val_eer": val_metrics["eer"],
            "val_acer": val_metrics["acer"],
            "val_apcer_max": val_metrics["apcer_max"],
            "val_bpcer": val_metrics["bpcer"],
            "val_per_domain_bpcer": val_metrics["per_domain_bpcer"],
            "selection_score": sel_score,
            "sec": round(dt, 2),
        }
        history.append(record)
        print(
            f"[Epoch {epoch+1:02d}/{cfg.epochs:02d}] "
            f"loss={avg_train.get('loss_total', 0.0):.4f} "
            f"(cls={avg_train.get('loss_cls', 0.0):.3f}, "
            f"patch={avg_train.get('loss_patch', 0.0):.3f}, "
            f"bag={avg_train.get('loss_bag', 0.0):.3f}) | "
            f"AUC={val_metrics['roc_auc']:.4f} EER={val_metrics['eer']:.4f} "
            f"ACER={val_metrics['acer']:.4f} APCER_max={val_metrics['apcer_max']:.4f} "
            f"dom_BPCER={val_metrics['per_domain_bpcer']} ({dt:.1f}s)"
        )

        if sel_score > best_score:
            best_score = sel_score
            best_logits = val_logits
            best_labels = val_labels
            ckpt = {
                "epoch": epoch + 1,
                "model_state_dict": eval_target.state_dict(),
                "config": cfg.to_dict(),
                "val_metrics": val_metrics,
                "selection_score": sel_score,
                "budget": budget,
            }
            torch.save(ckpt, out_dir / "checkpoint_best.pth")

    # Post-training temperature scaling & threshold calibration on validation logits
    if best_logits is not None and best_labels is not None:
        best_temp = fit_temperature(best_logits, best_labels)
        cal_logits = best_logits / best_temp
        shifted = cal_logits - np.max(cal_logits, axis=1, keepdims=True)
        cal_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        cal_metrics = compute_iso_metrics(best_labels, cal_probs[:, 0], threshold=None)
        cal_summary = {
            "temperature": best_temp,
            "eer_threshold": cal_metrics["eer_threshold"],
            "eer": cal_metrics["eer"],
            "roc_auc": cal_metrics["roc_auc"],
        }
        (out_dir / "calibration_summary.json").write_text(
            json.dumps(cal_summary, indent=2), encoding="utf-8"
        )
        # Update best checkpoint with calibrated temperature & threshold
        ckpt_path = out_dir / "checkpoint_best.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt["config"]["temperature"] = best_temp
        ckpt["config"]["decision_threshold"] = float(cal_metrics["eer_threshold"])
        ckpt["calibration"] = cal_summary
        torch.save(ckpt, ckpt_path)
        print(
            f"[Calibration] T={best_temp:.4f}, EER_threshold={cal_metrics['eer_threshold']:.4f}"
        )

    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"[Done] Saved best checkpoint & logs to {out_dir}")


if __name__ == "__main__":
    main()
