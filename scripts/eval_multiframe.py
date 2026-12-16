"""Video-level multi-frame fusion evaluation for IR-FAS-Next ONNX models.

Groups frames from the same video directory (`Path(ir_path).parent`) and evaluates
single-frame vs multi-frame aggregation (`min`, `p25`, `mean` on P(Real)).

Usage:
    python scripts/eval_multiframe.py \
        --data-root ./datasets \
        --protocol ./protocols/stage_a_final_test.txt \
        --onnx ./models/ir_compact_v3_int8.onnx \
        --output-json ./output/compact_mil_v3/eval_final_test_multiframe.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.dataset import load_unified_protocol, read_ir_grayscale
from ir_fas_next.inference import IRNextONNXEngine
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.preprocess import preprocess_ir_image


def aggregate_scores(vals: List[float], mode: str) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if mode == "min":
        return float(np.min(arr))
    if mode == "p25":
        return float(np.percentile(arr, 25))
    if mode == "mean":
        return float(np.mean(arr))
    raise ValueError(f"Unknown aggregation mode: {mode}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-frame video-level ONNX evaluation")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--protocol", type=str, default="./protocols/stage_a_final_test.txt")
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_unified_protocol(args.protocol, args.data_root)
    engine = IRNextONNXEngine(args.onnx, threshold=args.threshold, num_threads=args.threads)
    thresh = args.threshold if args.threshold is not None else engine.threshold

    scores: List[float] = []
    valid_samples = []
    buf: List[np.ndarray] = []

    def flush() -> None:
        if not buf:
            return
        probs = engine.predict_batch(np.stack(buf, axis=0))
        scores.extend(probs.tolist())
        buf.clear()

    for s in samples:
        img = read_ir_grayscale(s.ir_path)
        if img is None:
            continue
        buf.append(preprocess_ir_image(img, input_size=engine.input_size, use_clahe=engine.use_clahe))
        valid_samples.append(s)
        if len(buf) >= args.batch_size:
            flush()
    flush()

    # Group frames by video clip directory
    clips: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {"scores": [], "label": 0, "attack": "real", "domain": "CeFA"}
    )
    for s, sc in zip(valid_samples, scores):
        key = str(Path(s.ir_path).parent)
        c = clips[key]
        c["scores"].append(sc)
        c["label"] = s.label
        c["attack"] = s.attack_type
        c["domain"] = s.domain

    clip_list = list(clips.values())
    y_clip = np.asarray([c["label"] for c in clip_list], dtype=np.int64)
    atk_clip = [str(c["attack"]) for c in clip_list]
    dom_clip = [str(c["domain"]) for c in clip_list]

    report: Dict[str, object] = {
        "onnx": args.onnx,
        "protocol": args.protocol,
        "num_frames": len(valid_samples),
        "num_videos": len(clip_list),
        "avg_frames_per_video": round(len(valid_samples) / max(1, len(clip_list)), 2),
    }

    for mode in ("min", "p25", "mean"):
        agg = np.asarray([aggregate_scores(c["scores"], mode) for c in clip_list], dtype=np.float64)
        m = compute_iso_metrics(y_clip, agg, threshold=thresh, attack_types=atk_clip, domains=dom_clip)
        report[f"video_{mode}"] = m
        print(
            f"[Video-{mode:4s}] AUC={m['roc_auc']:.4f} EER={m['eer']*100:.2f}% "
            f"ACER={m['acer']*100:.2f}% BPCER={m['bpcer']*100:.2f}% "
            f"APCER_max={m['apcer_max']*100:.2f}% "
            f"TPR@FAR1e-3={m['tpr_at_far']['tpr@far=1e-03']*100:.1f}% "
            f"per_atk={ {k: round(v*100, 1) for k, v in m['per_attack_apcer'].items()} }"
        )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
