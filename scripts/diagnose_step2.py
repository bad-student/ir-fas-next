"""Step 2 Diagnosis: Feature map visualization + weight/activation distribution check.

Usage:
    # Auto-pick 1 real & 1 worst spoof from Step 1's badcases.json (or protocol):
    python scripts/diagnose_step2.py \
        --checkpoint ./output/exp_cdc06/checkpoint_best.pth \
        --badcases-json ./output/exp_cdc06/diag_step1/badcases.json \
        --protocol ./protocols/stage_a_val.txt \
        --data-root ./datasets \
        --output-dir ./output/exp_cdc06/diag_step2

    # Or pass two specific images manually:
    python scripts/diagnose_step2.py \
        --checkpoint ./output/exp_cdc06/checkpoint_best.pth \
        --real-image /path/to/real.jpg \
        --spoof-image /path/to/spoof.jpg \
        --output-dir ./output/exp_cdc06/diag_step2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from export_onnx_int8 import load_checkpoint_model
from ir_fas_next.dataset import load_unified_protocol, read_ir_grayscale
from ir_fas_next.model import IRSimpleNet, RepCDC2d
from ir_fas_next.preprocess import preprocess_ir_image


def _norm_u8(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return np.zeros_like(a, dtype=np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _feature_grid(feat_chw: np.ndarray, max_ch: int = 32, cols: int = 8, tile: int = 80) -> np.ndarray:
    """Render first `max_ch` feature map channels into a labeled grayscale grid."""
    c = min(feat_chw.shape[0], max_ch)
    rows = (c + cols - 1) // cols
    canvas = np.full((rows * tile, cols * tile), 20, dtype=np.uint8)
    for i in range(c):
        r, col = divmod(i, cols)
        ch = _norm_u8(feat_chw[i])
        patch = cv2.resize(ch, (tile, tile), interpolation=cv2.INTER_NEAREST)
        canvas[r * tile : (r + 1) * tile, col * tile : (col + 1) * tile] = patch
        cv2.putText(canvas, f"c{i}", (col * tile + 3, r * tile + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1)
    return canvas


def _mean_abs_heatmap(feat_chw: np.ndarray, size: int = 160) -> np.ndarray:
    energy = np.mean(np.abs(feat_chw), axis=0)
    u8 = cv2.resize(_norm_u8(energy), (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)


def _resolve_pair_images(
    real_path: Optional[str],
    spoof_path: Optional[str],
    badcases_json: Optional[str],
    protocol: Optional[str],
    data_root: str,
    input_size: int,
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    r_path, s_path = real_path, spoof_path
    r_tag, s_tag = "real", "spoof"

    if (not r_path or not s_path) and badcases_json and Path(badcases_json).is_file():
        data = json.loads(Path(badcases_json).read_text(encoding="utf-8"))
        if not s_path and data.get("worst_spoofs"):
            s0 = data["worst_spoofs"][0]
            s_path = s0["ir_path"]
            s_tag = f"worst_spoof({s0['attack_type']})"
        if not r_path and data.get("worst_reals"):
            r0 = data["worst_reals"][0]
            r_path = r0["ir_path"]
            r_tag = f"worst_real({r0['domain']})"

    if (not r_path or not s_path) and protocol and Path(protocol).is_file():
        samples = load_unified_protocol(protocol, data_root)
        if not r_path:
            for s in samples:
                if s.label == 0:
                    r_path, r_tag = s.ir_path, f"real({s.domain})"
                    break
        if not s_path:
            for s in samples:
                if s.label == 1:
                    s_path, s_tag = s.ir_path, f"spoof({s.attack_type})"
                    break

    real_img = read_ir_grayscale(r_path) if r_path else None
    spoof_img = read_ir_grayscale(s_path) if s_path else None

    # Synthetic fallback so script also works without dataset on disk
    if real_img is None:
        rng = np.random.default_rng(0)
        real_img = np.clip(rng.normal(128, 30, size=(input_size, input_size)), 0, 255).astype(np.uint8)
        r_tag = "synthetic_real"
    if spoof_img is None:
        spoof_img = real_img.copy()
        spoof_img[::4, :] = np.clip(spoof_img[::4, :].astype(int) + 60, 0, 255).astype(np.uint8)
        s_tag = "synthetic_spoof"

    return real_img, spoof_img, r_tag, s_tag


def visualize_features(
    model: IRSimpleNet,
    real_img: np.ndarray,
    spoof_img: np.ndarray,
    real_tag: str,
    spoof_tag: str,
    input_size: int,
    output_dir: Path,
) -> None:
    """Save Stem feature grids and a Real-vs-Spoof 4-stage activation energy comparison."""
    model.eval()
    taps = {
        "stem0": model.stem[0],
        "stage1": model.stage1,
        "stage2": model.stage2,
        "stage3": model.stage3,
    }
    captured: Dict[str, np.ndarray] = {}
    handles = [
        mod.register_forward_hook(lambda m, inp, out, k=k: captured.__setitem__(k, out.detach().cpu().numpy()[0]))
        for k, mod in taps.items()
    ]

    def run_one(img_u8: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
        captured.clear()
        x = torch.from_numpy(preprocess_ir_image(img_u8, input_size=input_size)[np.newaxis, ...])
        with torch.no_grad():
            logits = model(x).numpy()[0]
        shifted = logits - logits.max()
        p_real = float(np.exp(shifted[0]) / np.exp(shifted).sum())
        return dict(captured), p_real

    feats_r, p_r = run_one(real_img)
    feats_s, p_s = run_one(spoof_img)
    for h in handles:
        h.remove()

    # 1. All channels of Stem[0] (3x3 Conv or RepCDC2d)
    cv2.imwrite(str(output_dir / "feat_stem0_real.png"), _feature_grid(feats_r["stem0"]))
    cv2.imwrite(str(output_dir / "feat_stem0_spoof.png"), _feature_grid(feats_s["stem0"]))

    # 2. Side-by-side overview: Original + Stem0 / Stage1 / Stage2 / Stage3 activation maps
    tile = 160
    header_h = 28
    cols = 5
    canvas = np.full((2 * (tile + header_h), cols * tile, 3), 24, dtype=np.uint8)
    col_names = ["Input", "Stem[0]", "Stage1", "Stage2", "Stage3"]

    for row_idx, (img_u8, feats, tag, prob) in enumerate([
        (real_img, feats_r, real_tag, p_r),
        (spoof_img, feats_s, spoof_tag, p_s),
    ]):
        y0 = row_idx * (tile + header_h)
        orig = cv2.cvtColor(cv2.resize(img_u8, (tile, tile)), cv2.COLOR_GRAY2BGR)
        tiles = [
            orig,
            _mean_abs_heatmap(feats["stem0"], tile),
            _mean_abs_heatmap(feats["stage1"], tile),
            _mean_abs_heatmap(feats["stage2"], tile),
            _mean_abs_heatmap(feats["stage3"], tile),
        ]
        for c_idx, (t_img, cname) in enumerate(zip(tiles, col_names)):
            x0 = c_idx * tile
            canvas[y0 + header_h : y0 + header_h + tile, x0 : x0 + tile] = t_img
            label = f"{tag[:14]} P(R)={prob:.2f}" if c_idx == 0 else cname
            cv2.putText(canvas, label, (x0 + 5, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)

    cv2.imwrite(str(output_dir / "feat_overview_real_vs_spoof.png"), canvas)


def inspect_reparam_weights(train_model: IRSimpleNet) -> List[Dict[str, object]]:
    """Compare RepCDC2d weights before vs after folding (critical for Round 3 multi-branch)."""
    rows: List[Dict[str, object]] = []
    for name, mod in train_model.named_modules():
        if isinstance(mod, RepCDC2d):
            w_raw = mod.conv.weight.detach().abs().cpu().numpy().ravel()
            w_eff = mod._effective_weight().detach().abs().cpu().numpy().ravel()
            raw_max = float(w_raw.max())
            eff_max = float(w_eff.max())
            eff_p99 = float(np.percentile(w_eff, 99.0))
            rows.append({
                "layer": name,
                "theta": mod.theta,
                "groups": mod.groups,
                "raw_max": round(raw_max, 4),
                "folded_max": round(eff_max, 4),
                "folded_outlier": round(eff_max / max(eff_p99, 1e-8), 2),
            })
    return rows


def inspect_deploy_distributions(
    deploy_model: IRSimpleNet,
    calib_imgs: np.ndarray,
) -> List[Dict[str, object]]:
    """Record per-layer weight & activation ranges/outliers on deployed model."""
    deploy_model.eval()
    act_mins: Dict[str, float] = {}
    act_maxs: Dict[str, float] = {}
    act_samples: Dict[str, List[np.ndarray]] = {}

    handles = []
    for name, mod in deploy_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            def _hook(m, inp, out, layer_name=name):
                arr = out.detach().cpu().numpy()
                act_mins[layer_name] = min(act_mins.get(layer_name, float("inf")), float(arr.min()))
                act_maxs[layer_name] = max(act_maxs.get(layer_name, float("-inf")), float(arr.max()))
                # Subsample up to 4096 values per batch for fast percentile calculation
                flat = np.abs(arr).ravel()
                step = max(1, len(flat) // 4096)
                act_samples.setdefault(layer_name, []).append(flat[::step])

            handles.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        x = torch.from_numpy(calib_imgs)
        for i in range(0, len(x), 16):
            deploy_model(x[i : i + 16])

    for h in handles:
        h.remove()

    rows: List[Dict[str, object]] = []
    for name, mod in deploy_model.named_modules():
        if not isinstance(mod, (nn.Conv2d, nn.Linear)):
            continue
        w = mod.weight.detach().abs().cpu().numpy().ravel()
        w_max = float(w.max())
        w_p99 = float(np.percentile(w, 99.0))
        w_outlier = w_max / max(w_p99, 1e-8)

        a_all = np.concatenate(act_samples.get(name, [np.zeros(1)]))
        a_abs_max = float(a_all.max())
        a_p99 = float(np.percentile(a_all, 99.0))
        a_outlier = a_abs_max / max(a_p99, 1e-8)

        rows.append({
            "layer": name,
            "type": mod.__class__.__name__,
            "w_max": round(w_max, 4),
            "w_outlier": round(w_outlier, 2),
            "act_min": round(act_mins.get(name, 0.0), 3),
            "act_max": round(act_maxs.get(name, 0.0), 3),
            "act_outlier": round(a_outlier, 2),
            "risk": bool(w_outlier > 3.5 or a_outlier > 3.5),
        })
    return rows


def _load_calib_tensor(protocol: Optional[str], data_root: str, input_size: int, n: int) -> np.ndarray:
    if protocol and Path(protocol).is_file():
        samples = load_unified_protocol(protocol, data_root)
        rng = np.random.default_rng(42)
        indices = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
        imgs = []
        for idx in indices:
            im = read_ir_grayscale(samples[int(idx)].ir_path)
            if im is not None:
                imgs.append(preprocess_ir_image(im, input_size=input_size))
        if imgs:
            return np.stack(imgs, axis=0)
    rng = np.random.default_rng(42)
    return rng.uniform(-1.0, 1.0, size=(min(n, 16), 1, input_size, input_size)).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2 Diagnosis: Feature Maps + Weight/Activation Stats")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint_best.pth")
    p.add_argument("--real-image", type=str, default=None, help="Optional path to a Real IR image")
    p.add_argument("--spoof-image", type=str, default=None, help="Optional path to a Spoof IR image")
    p.add_argument("--badcases-json", type=str, default=None, help="Optional badcases.json from Step 1")
    p.add_argument("--protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--calib-samples", type=int, default=64, help="Images used to inspect activation ranges")
    p.add_argument("--output-dir", type=str, default="./output/diag_step2")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_model, cfg = load_checkpoint_model(args.checkpoint)
    input_size = int(cfg.get("input_size", 128))

    # 2A. Feature maps
    print(f"\n=== [Step 2A] 特征图导出 (cdc_theta={cfg.get('cdc_theta')}) ===")
    real_img, spoof_img, r_tag, s_tag = _resolve_pair_images(
        args.real_image, args.spoof_image, args.badcases_json, args.protocol, args.data_root, input_size
    )
    visualize_features(train_model, real_img, spoof_img, r_tag, s_tag, input_size, out_dir)
    print(f"样本对: {r_tag} vs {s_tag}")
    print(f"[Saved] {out_dir / 'feat_overview_real_vs_spoof.png'} (4个Stage总览对比)")
    print(f"[Saved] {out_dir / 'feat_stem0_real.png'} / feat_stem0_spoof.png (第一层32通道细节)")

    # 2B. RepCDC folding weight check + Deploy weight/activation distribution
    reparam_rows = inspect_reparam_weights(train_model)
    if reparam_rows:
        print("\n=== [Step 2B-1] RepCDC2d 折叠前后权重最大值对比 ===")
        print(f"{'Layer':<28} {'theta':>5} {'groups':>6} {'折叠前max':>9} {'折叠后max':>9} {'离群倍数':>8}")
        print("-" * 72)
        for r in reparam_rows:
            print(
                f"{r['layer']:<28} {r['theta']:>5.2f} {r['groups']:>6d} "
                f"{r['raw_max']:>9.4f} {r['folded_max']:>9.4f} {r['folded_outlier']:>7.2f}x"
            )

    deploy_model = train_model.get_deploy_model()
    calib = _load_calib_tensor(args.protocol, args.data_root, input_size, args.calib_samples)
    dist_rows = inspect_deploy_distributions(deploy_model, calib)

    print(f"\n=== [Step 2B-2] 部署态权重 & 激活分布检查 (样本数={len(calib)}，标 [!] 表示离群值偏大、INT8 易掉点) ===")
    print(f"{'Layer':<28} {'W_max':>7} {'W离群':>6} {'Act_min':>8} {'Act_max':>8} {'A离群':>6}  风险")
    print("-" * 78)
    for r in dist_rows:
        flag = "[!] 留意" if r["risk"] else ""
        print(
            f"{r['layer']:<28} {r['w_max']:>7.3f} {r['w_outlier']:>5.1f}x "
            f"{r['act_min']:>8.2f} {r['act_max']:>8.2f} {r['act_outlier']:>5.1f}x  {flag}"
        )

    stats_out = {"config": cfg, "reparam_weights": reparam_rows, "deploy_distributions": dist_rows}
    (out_dir / "quant_dist_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_dir / 'quant_dist_stats.json'}")


if __name__ == "__main__":
    main()
