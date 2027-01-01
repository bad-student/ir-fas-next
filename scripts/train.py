"""Minimal training script for single-branch IRSimpleNet convolution experiments.

Usage:
    # Fast smoke test (CPU or GPU, synthetic data):
    python scripts/train.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run

    # Real training on CeFA + SURF:
    python scripts/train.py \
        --config configs/base_cnn.json \
        --data-root ./datasets \
        --train-protocol ./protocols/stage_a_train.txt \
        --val-protocol ./protocols/stage_a_val.txt \
        --output-dir ./output/exp_base \
        --amp --balanced-sampler
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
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
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.model import build_ir_next_model, summarize_edge_budget


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_balanced_sampler(
    samples: List[IRSample],
    epoch_samples: Optional[int] = None,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Simple class-balanced sampler (50% Real / 50% Spoof per epoch)."""
    counts = Counter(s.label for s in samples)
    weights = [0.5 / max(counts[s.label], 1) for s in samples]
    num_draw = min(len(samples), int(epoch_samples)) if epoch_samples else len(samples)
    gen = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_draw,
        replacement=True,
        generator=gen,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    all_attacks: List[str] = []
    all_domains: List[str] = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        logits = model(imgs)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.extend(batch["label"].numpy().tolist())
        all_attacks.extend(list(batch["attack_type"]))
        all_domains.extend(list(batch["domain"]))

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    shifted = logits_np - np.max(logits_np, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    real_scores = probs[:, 0]

    return compute_iso_metrics(
        labels_np,
        real_scores,
        threshold=None,
        attack_types=all_attacks,
        domains=all_domains,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train minimal single-branch IRSimpleNet")
    p.add_argument("--config", type=str, default="configs/base_cnn.json")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--train-protocol", type=str, default="./protocols/stage_a_train.txt")
    p.add_argument("--val-protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--output-dir", type=str, default="./output/exp_base")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--cdc-theta", type=float, default=None, help="Override cdc_theta (e.g. 0.0 to disable CDC)")
    p.add_argument("--width-mult", type=float, default=None, help="Override width_mult to align MACs")
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--balanced-sampler", action="store_true")
    p.add_argument("--epoch-samples", type=int, default=120000)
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
    if args.cdc_theta is not None:
        cfg.cdc_theta = args.cdc_theta
    if args.width_mult is not None:
        cfg.width_mult = args.width_mult
    if args.seed is not None:
        cfg.seed = args.seed

    seed_everything(cfg.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "resolved_config.json")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"[Train] Device={device} | arch={cfg.arch} | width={cfg.width_mult} | cdc_theta={cfg.cdc_theta}")

    if args.dry_run:
        train_ds = SyntheticIRNextDataset(num_samples=96, input_size=cfg.input_size, seed=cfg.seed)
        val_ds = SyntheticIRNextDataset(num_samples=48, input_size=cfg.input_size, seed=cfg.seed + 1)
        train_sampler = None
        workers = 0
    else:
        train_samples = load_unified_protocol(args.train_protocol, args.data_root)
        val_samples = load_unified_protocol(args.val_protocol, args.data_root)
        print(f"[Data] Train={len(train_samples)} | Val={len(val_samples)}")
        train_ds = IRNextDataset(
            train_samples, input_size=cfg.input_size, is_train=True, p_geom_aug=cfg.p_geom_aug
        )
        val_ds = IRNextDataset(val_samples, input_size=cfg.input_size, is_train=False)
        train_sampler = (
            build_balanced_sampler(train_samples, epoch_samples=args.epoch_samples, seed=cfg.seed)
            if args.balanced_sampler
            else None
        )
        workers = args.num_workers

    loader_gen = torch.Generator().manual_seed(cfg.seed)
    effective_train_len = len(train_sampler) if train_sampler is not None else len(train_ds)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=workers,
        worker_init_fn=_worker_init_fn if workers > 0 else None,
        generator=loader_gen,
        pin_memory=(device.type == "cuda"),
        drop_last=effective_train_len >= cfg.batch_size,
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
        dropout_prob=cfg.dropout,
    ).to(device)

    budget = summarize_edge_budget(model.get_deploy_model(), input_size=cfg.input_size)
    print(f"[Budget] Deploy Params={budget['params_M']:.3f}M | Deploy MACs={budget['macs_M']:.1f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, cfg.warmup_epochs))
        progress = (epoch_idx - cfg.warmup_epochs) / float(max(1, cfg.epochs - cfg.warmup_epochs))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    best_key = (float("inf"), 1.0)  # (val_eer, -val_roc_auc)
    history: List[Dict[str, object]] = []

    for epoch in range(cfg.epochs):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        steps = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = (
                torch.amp.autocast("cuda", enabled=use_amp)
                if hasattr(torch.amp, "autocast")
                else torch.cuda.amp.autocast(enabled=use_amp)
            )
            with autocast_ctx:
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        val_metrics = evaluate_model(model, val_loader, device)
        dt = time.perf_counter() - t0

        val_eer = float(val_metrics["eer"])
        val_auc = float(val_metrics["roc_auc"])
        record = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": avg_loss,
            "val_roc_auc": val_auc,
            "val_eer": val_eer,
            "val_acer": val_metrics["acer"],
            "val_per_domain_bpcer": val_metrics["per_domain_bpcer"],
            "sec": round(dt, 2),
        }
        history.append(record)
        print(
            f"[Epoch {epoch+1:02d}/{cfg.epochs:02d}] "
            f"loss={avg_loss:.4f} | AUC={val_auc:.4f} "
            f"EER={val_eer:.4f} ACER={val_metrics['acer']:.4f} ({dt:.1f}s)"
        )

        cur_key = (val_eer, -val_auc)
        if cur_key < best_key:
            best_key = cur_key
            cfg.decision_threshold = float(val_metrics["eer_threshold"])
            cfg.save_json(out_dir / "resolved_config.json")
            ckpt = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "config": cfg.to_dict(),
                "val_metrics": val_metrics,
                "budget": budget,
            }
            torch.save(ckpt, out_dir / "checkpoint_best.pth")

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Done] Best val EER={best_key[0]:.4f} (AUC={-best_key[1]:.4f}) | Saved to {out_dir}")


if __name__ == "__main__":
    main()
