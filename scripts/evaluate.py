"""Unified ISO/IEC 30107-3 & cross-domain evaluation script for IR-FAS-Next.

Usage:
    python scripts/evaluate.py \
        --data-root ./datasets \
        --protocol ./protocols/stage_a_final_test.txt \
        --onnx-fp32 ./models/ir_specgeo_fp32.onnx \
        --onnx-int8 ./models/ir_specgeo_int8.onnx \
        --output-json ./output/specgeo_v1/eval_final_test.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.dataset import IRSample, load_unified_protocol, read_ir_grayscale
from ir_fas_next.inference import IRNextONNXEngine
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.preprocess import preprocess_ir_image


def eval_onnx_engine(
    engine: IRNextONNXEngine,
    samples: List[IRSample],
    batch_size: int = 64,
    threshold_override: Optional[float] = None,
) -> Tuple[Dict[str, object], np.ndarray]:
    scores: List[float] = []
    labels: List[int] = []
    attacks: List[str] = []
    domains: List[str] = []

    buf: List[np.ndarray] = []
    t0 = time.perf_counter()

    def flush() -> None:
        if not buf:
            return
        batch = np.stack(buf, axis=0)
        probs = engine.predict_batch(batch)
        scores.extend(probs.tolist())
        buf.clear()

    for s in samples:
        img = read_ir_grayscale(s.ir_path)
        if img is None:
            continue
        arr = preprocess_ir_image(img, input_size=engine.input_size, use_clahe=engine.use_clahe)
        buf.append(arr)
        labels.append(s.label)
        attacks.append(s.attack_type)
        domains.append(s.domain)
        if len(buf) >= batch_size:
            flush()
    flush()
    elapsed = time.perf_counter() - t0

    scores_np = np.asarray(scores, dtype=np.float64)
    labels_np = np.asarray(labels, dtype=np.int64)
    thresh = threshold_override if threshold_override is not None else engine.threshold
    metrics = compute_iso_metrics(
        labels_np, scores_np, threshold=thresh, attack_types=attacks, domains=domains
    )
    return {
        "metrics": metrics,
        "latency_ms_per_img": round(elapsed * 1000.0 / max(1, len(scores_np)), 3),
    }, scores_np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate IR-FAS-Next ONNX models")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--onnx-fp32", type=str, default=None)
    p.add_argument("--onnx-int8", type=str, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_unified_protocol(args.protocol, args.data_root)
    report: Dict[str, object] = {
        "protocol": args.protocol,
        "num_samples": len(samples),
    }

    fp32_scores: Optional[np.ndarray] = None
    int8_scores: Optional[np.ndarray] = None

    if args.onnx_fp32:
        eng = IRNextONNXEngine(args.onnx_fp32, threshold=args.threshold, num_threads=args.threads)
        res, fp32_scores = eval_onnx_engine(
            eng, samples, batch_size=args.batch_size, threshold_override=args.threshold
        )
        report["onnx_fp32"] = res
        m = res["metrics"]
        print(
            f"[FP32] AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} ACER={m['acer']:.4f} "
            f"APCER_max={m['apcer_max']:.4f} BPCER={m['bpcer']:.4f} "
            f"dom_BPCER={m['per_domain_bpcer']} ({res['latency_ms_per_img']} ms/img)"
        )

    if args.onnx_int8:
        eng = IRNextONNXEngine(args.onnx_int8, threshold=args.threshold, num_threads=args.threads)
        res, int8_scores = eval_onnx_engine(
            eng, samples, batch_size=args.batch_size, threshold_override=args.threshold
        )
        report["onnx_int8"] = res
        m = res["metrics"]
        print(
            f"[INT8] AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} ACER={m['acer']:.4f} "
            f"APCER_max={m['apcer_max']:.4f} BPCER={m['bpcer']:.4f} "
            f"dom_BPCER={m['per_domain_bpcer']} ({res['latency_ms_per_img']} ms/img)"
        )

    if fp32_scores is not None and int8_scores is not None and len(fp32_scores) == len(int8_scores):
        diff = np.abs(fp32_scores - int8_scores)
        report["fp32_vs_int8_diff"] = {
            "mean_abs_prob_diff": float(np.mean(diff)),
            "max_abs_prob_diff": float(np.max(diff)),
        }
        print(
            f"[Drift] mean_abs_prob_diff={report['fp32_vs_int8_diff']['mean_abs_prob_diff']:.5f} "
            f"max_abs_prob_diff={report['fp32_vs_int8_diff']['max_abs_prob_diff']:.5f}"
        )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
