"""Step 1 Diagnosis: ONNX layer/stage profiling + worst Bad Case contact sheets.

Usage:
    python scripts/diagnose_step1.py \
        --onnx ./output/exp_cdc06/model_int8.onnx \
        --protocol ./protocols/stage_a_val.txt \
        --data-root ./datasets \
        --output-dir ./output/exp_cdc06/diag_step1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.dataset import IRSample, load_unified_protocol, read_ir_grayscale
from ir_fas_next.inference import IRNextONNXEngine
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.preprocess import preprocess_ir_image


def _infer_stage(text: str, op_type: str) -> str:
    low = text.lower()
    if "stem" in low:
        return "stem"
    if "stage1" in low:
        return "stage1"
    if "stage2" in low:
        return "stage2"
    if "stage3" in low:
        return "stage3"
    if "/pool/" in low or "/fc/" in low or "fc." in low or op_type in ("Gemm", "GlobalAveragePool"):
        return "head"
    return "other"


def _extract_readable_layer(node: onnx.NodeProto) -> Tuple[str, str]:
    """Recover original stage and layer name from an ORT-optimized node's tensors."""
    # Prefer node outputs first (describes THIS op rather than the upstream op)
    for out in node.output:
        if any(k in out for k in ("stem", "stage1", "stage2", "stage3", "fc", "pool")):
            clean = re.sub(r"(_quantized|_DequantizeLinear.*|_QuantizeLinear.*|_output_\d+.*|_scale|_zero_point)$", "", out)
            clean = clean.lstrip("/")
            if clean:
                return _infer_stage(clean, node.op_type), clean
    for inp in node.input:
        if any(k in inp for k in ("stem", "stage1", "stage2", "stage3", "fc", "pool")):
            clean = re.sub(r"(_quantized|_DequantizeLinear.*|_QuantizeLinear.*|_output_\d+.*|_scale|_zero_point)$", "", inp)
            clean = clean.lstrip("/")
            if clean:
                return _infer_stage(clean, node.op_type), clean
    joined = " ".join([node.name] + list(node.input) + list(node.output))
    return _infer_stage(joined, node.op_type), node.name


def profile_onnx_model(
    onnx_path: str | Path,
    input_size: int = 128,
    warmup: int = 10,
    runs: int = 50,
    num_threads: int = 1,
) -> Dict[str, object]:
    """Run ORT profiling and summarize latency by stage and slowest nodes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        opt_model_path = str(Path(tmpdir) / "opt_model.onnx")
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.optimized_model_filepath = opt_model_path
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        dummy = np.random.randn(1, 1, input_size, input_size).astype(np.float32)

        for _ in range(warmup + runs):
            sess.run(None, {input_name: dummy})

        prof_file = sess.end_profiling()
        try:
            events = json.loads(Path(prof_file).read_text(encoding="utf-8"))
        finally:
            if prof_file and os.path.exists(prof_file):
                os.remove(prof_file)

        # Build mapping from ORT-optimized node name -> (stage, readable_layer_name)
        node_meta: Dict[str, Tuple[str, str]] = {}
        if os.path.isfile(opt_model_path):
            opt_graph = onnx.load(opt_model_path).graph
            for n in opt_graph.node:
                if n.name:
                    node_meta[n.name] = _extract_readable_layer(n)

    node_durs: Dict[str, List[float]] = defaultdict(list)
    node_ops: Dict[str, str] = {}
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        name = str(ev.get("name", ""))
        dur = float(ev.get("dur", 0.0))  # microseconds
        op = str(ev.get("args", {}).get("op_name", ""))
        node_durs[name].append(dur)
        if op:
            node_ops[name] = op

    node_stats: List[Dict[str, object]] = []
    stage_ms: Dict[str, float] = defaultdict(float)

    for raw_name, durs in node_durs.items():
        trimmed = durs[warmup:] if len(durs) > warmup else durs
        mean_ms = float(np.mean(trimmed)) / 1000.0
        op = node_ops.get(raw_name, "Unknown")
        base_name = raw_name[:-len("_kernel_time")] if raw_name.endswith("_kernel_time") else raw_name
        if base_name in node_meta:
            stage, readable = node_meta[base_name]
        else:
            stage = _infer_stage(base_name, op)
            readable = base_name
        stage_ms[stage] += mean_ms
        node_stats.append({
            "name": readable,
            "raw_name": base_name,
            "op": op,
            "stage": stage,
            "ms": mean_ms,
        })

    total_ms = sum(stage_ms.values())
    node_stats.sort(key=lambda x: float(x["ms"]), reverse=True)
    for item in node_stats:
        item["pct"] = (float(item["ms"]) / total_ms * 100.0) if total_ms > 0 else 0.0

    stage_order = ["stem", "stage1", "stage2", "stage3", "head", "other"]
    stages_summary = []
    for st in stage_order:
        if st in stage_ms and stage_ms[st] > 0:
            stages_summary.append({
                "stage": st,
                "ms": round(stage_ms[st], 4),
                "pct": round(stage_ms[st] / total_ms * 100.0, 2) if total_ms > 0 else 0.0,
            })

    return {
        "onnx_path": str(onnx_path),
        "threads": num_threads,
        "runs": runs,
        "total_node_ms": round(total_ms, 4),
        "by_stage": stages_summary,
        "top_nodes": [
            {
                "name": str(n["name"]),
                "op": str(n["op"]),
                "stage": str(n["stage"]),
                "ms": round(float(n["ms"]), 4),
                "pct": round(float(n["pct"]), 2),
            }
            for n in node_stats[:15]
        ],
    }


def _make_contact_sheet(
    items: List[Dict[str, object]],
    title_prefix: str,
    tile_size: int = 160,
    cols: int = 5,
) -> Optional[np.ndarray]:
    if not items:
        return None
    header_h = 38
    cell_h = tile_size + header_h
    cell_w = tile_size
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)

    for idx, item in enumerate(items):
        r, c = divmod(idx, cols)
        y0, x0 = r * cell_h, c * cell_w

        img = read_ir_grayscale(str(item["ir_path"]))
        if img is None:
            img = np.zeros((tile_size, tile_size), dtype=np.uint8)
        resized = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        canvas[y0 + header_h : y0 + cell_h, x0 : x0 + cell_w] = bgr

        # Draw dark label bar + border
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), (70, 70, 70), 1)
        prob = float(item["real_prob"])
        atk = str(item["attack_type"])
        dom = str(item["domain"])
        line1 = f"#{idx + 1} P(R)={prob:.3f}"
        line2 = f"{atk} | {dom}"
        color = (80, 120, 255) if title_prefix == "SPOOF" else (80, 220, 255)
        cv2.putText(canvas, line1, (x0 + 5, y0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0 + 5, y0 + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

    return canvas


def collect_bad_cases(
    onnx_path: str | Path,
    protocol: str | Path,
    data_root: str | Path,
    output_dir: Path,
    top_k: int = 20,
    batch_size: int = 64,
    num_threads: int = 4,
    max_samples: int = 0,
) -> Dict[str, object]:
    samples: List[IRSample] = load_unified_protocol(protocol, data_root)
    if max_samples > 0 and len(samples) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[int(i)] for i in sorted(idx)]

    engine = IRNextONNXEngine(onnx_path, num_threads=num_threads)
    records: List[Dict[str, object]] = []
    buf: List[np.ndarray] = []
    buf_samples: List[IRSample] = []
    num_skipped = 0

    def flush() -> None:
        if not buf:
            return
        probs = engine.predict_batch(np.stack(buf, axis=0))
        for s, p in zip(buf_samples, probs.tolist()):
            records.append({
                "ir_path": s.ir_path,
                "rel_path": s.rel_path,
                "label": s.label,
                "attack_type": s.attack_type,
                "domain": s.domain,
                "real_prob": float(p),
            })
        buf.clear()
        buf_samples.clear()

    for s in samples:
        img = read_ir_grayscale(s.ir_path)
        if img is None:
            num_skipped += 1
            continue
        buf.append(preprocess_ir_image(img, input_size=engine.input_size))
        buf_samples.append(s)
        if len(buf) >= batch_size:
            flush()
    flush()

    spoof_png = output_dir / "worst_spoof.png"
    real_png = output_dir / "worst_real.png"

    if not records:
        spoof_png.unlink(missing_ok=True)
        real_png.unlink(missing_ok=True)
        summary = {
            "protocol": str(protocol),
            "num_samples": len(samples),
            "num_evaluated": 0,
            "num_skipped": num_skipped,
            "roc_auc": 0.0,
            "eer": 0.0,
            "eer_threshold": 0.5,
            "top_k": top_k,
            "worst_spoof_attack_counts": {},
            "worst_real_domain_counts": {},
            "worst_spoofs": [],
            "worst_reals": [],
        }
        (output_dir / "badcases.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    y_true = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    scores = np.asarray([float(r["real_prob"]) for r in records], dtype=np.float64)
    attacks = [str(r["attack_type"]) for r in records]
    domains = [str(r["domain"]) for r in records]
    metrics = compute_iso_metrics(y_true, scores, threshold=None, attack_types=attacks, domains=domains)

    # Worst spoofs: true spoof (label=1) with HIGHEST P(Real)
    spoofs = [r for r in records if int(r["label"]) == 1]
    spoofs.sort(key=lambda r: float(r["real_prob"]), reverse=True)
    worst_spoofs = spoofs[:top_k]

    # Worst reals: true real (label=0) with LOWEST P(Real)
    reals = [r for r in records if int(r["label"]) == 0]
    reals.sort(key=lambda r: float(r["real_prob"]))
    worst_reals = reals[:top_k]

    spoof_sheet = _make_contact_sheet(worst_spoofs, title_prefix="SPOOF")
    real_sheet = _make_contact_sheet(worst_reals, title_prefix="REAL")
    if spoof_sheet is not None:
        cv2.imwrite(str(spoof_png), spoof_sheet)
    else:
        spoof_png.unlink(missing_ok=True)
    if real_sheet is not None:
        cv2.imwrite(str(real_png), real_sheet)
    else:
        real_png.unlink(missing_ok=True)

    summary = {
        "protocol": str(protocol),
        "num_samples": len(samples),
        "num_evaluated": len(records),
        "num_skipped": num_skipped,
        "roc_auc": round(float(metrics["roc_auc"]), 5),
        "eer": round(float(metrics["eer"]), 5),
        "eer_threshold": round(float(metrics["eer_threshold"]), 5),
        "top_k": top_k,
        "worst_spoof_attack_counts": dict(Counter(str(r["attack_type"]) for r in worst_spoofs)),
        "worst_real_domain_counts": dict(Counter(str(r["domain"]) for r in worst_reals)),
        "worst_spoofs": worst_spoofs,
        "worst_reals": worst_reals,
    }
    (output_dir / "badcases.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1 Diagnosis: ONNX Profiling + Bad Case Export")
    p.add_argument("--onnx", type=str, required=True, help="Path to FP32 or INT8 ONNX model")
    p.add_argument("--protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--output-dir", type=str, default="./output/diag_step1")
    p.add_argument("--input-size", type=int, default=128)
    p.add_argument("--profile-runs", type=int, default=50)
    p.add_argument("--profile-threads", type=int, default=1, help="1 thread gives cleanest per-layer timings")
    p.add_argument("--top-k", type=int, default=20, help="Number of worst spoof & real images to save")
    p.add_argument("--max-samples", type=int, default=0, help="0 = evaluate full protocol; >0 = random subset")
    p.add_argument("--skip-badcases", action="store_true", help="Only run ONNX profiling")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1A. Profiling
    print(f"\n=== [Step 1A] ONNX 逐层耗时体检 ({args.onnx}, threads={args.profile_threads}) ===")
    prof = profile_onnx_model(
        args.onnx,
        input_size=args.input_size,
        runs=args.profile_runs,
        num_threads=args.profile_threads,
    )
    (out_dir / "profile_summary.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")

    print(f"单帧算子总耗时: {prof['total_node_ms']:.3f} ms\n")
    print(f"{'Stage':<12} {'耗时(ms)':>10} {'占比(%)':>10}")
    print("-" * 34)
    for row in prof["by_stage"]:
        print(f"{row['stage']:<12} {row['ms']:>10.4f} {row['pct']:>9.1f}%")

    print("\n最慢的前 10 个算子:")
    print(f"{'Stage':<9} {'Op':<18} {'耗时(ms)':>9} {'占比':>7}  Node")
    print("-" * 80)
    for n in prof["top_nodes"][:10]:
        print(f"{n['stage']:<9} {n['op']:<18} {n['ms']:>9.4f} {n['pct']:>6.1f}%  {n['name']}")

    # 1B. Bad cases
    if not args.skip_badcases and Path(args.protocol).is_file():
        print(f"\n=== [Step 1B] 错题本导出 ({args.protocol}) ===")
        bc = collect_bad_cases(
            args.onnx,
            args.protocol,
            args.data_root,
            out_dir,
            top_k=args.top_k,
            max_samples=args.max_samples,
        )
        if bc["num_skipped"]:
            print(
                f"[WARN] {bc['num_skipped']}/{bc['num_samples']} 张图片读取失败已跳过，"
                f"请确认 --data-root 与 protocol 中的路径是否匹配"
            )
        if bc["num_evaluated"] == 0:
            print("[WARN] 没有任何可读样本参与评测，badcases.json 中的指标与 Top-K 均无意义")
        print(f"评测样本数: {bc['num_evaluated']} | AUC={bc['roc_auc']:.4f} | EER={bc['eer']:.4f}")
        print(f"漏检最惨 Top-{bc['top_k']} 假脸分布: {bc['worst_spoof_attack_counts']}")
        print(f"误伤最惨 Top-{bc['top_k']} 真脸分布: {bc['worst_real_domain_counts']}")
        for name, label in (("worst_spoof.png", "漏检假脸拼图"), ("worst_real.png", "误伤真脸拼图")):
            sheet_path = out_dir / name
            if sheet_path.is_file():
                print(f"[Saved] {sheet_path}")
            else:
                print(f"[Skip] {label} 未生成（没有对应坏例）: {sheet_path}")
        print(f"[Saved] {out_dir / 'badcases.json'}")
    else:
        print("\n[Step 1B] 已跳过错题本导出。")


if __name__ == "__main__":
    main()
