"""Reparameterize IRSimpleNet, verify equivalence, export FP32 ONNX, and quantize to INT8.

Usage:
    python scripts/export_onnx_int8.py \
        --checkpoint ./output/exp_base/checkpoint_best.pth \
        --output-onnx ./output/exp_base/model_fp32.onnx \
        --output-int8 ./output/exp_base/model_int8.onnx \
        --quant-mode static \
        --calib-protocol ./protocols/stage_a_val.txt \
        --data-root ./datasets
"""

from __future__ import annotations

import argparse
import inspect
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.dataset import load_unified_protocol, read_ir_grayscale
from ir_fas_next.model import IRSimpleNet, build_ir_next_model, summarize_edge_budget
from ir_fas_next.preprocess import preprocess_ir_image


class IRCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, batches: List[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{input_name: b} for b in batches])

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)


def load_checkpoint_model(
    checkpoint_path: str | Path,
) -> Tuple[IRSimpleNet, Dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    model = build_ir_next_model(
        arch=str(cfg.get("arch", "ir_simple")),
        num_channels=int(cfg.get("num_channels", 1)),
        num_classes=int(cfg.get("num_classes", 2)),
        width_mult=float(cfg.get("width_mult", 1.0)),
        cdc_theta=float(cfg.get("cdc_theta", 0.6)),
        dropout_prob=float(cfg.get("dropout", 0.2)),
    )
    state_dict = ckpt.get("model_state_dict", ckpt)
    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model, cfg


def verify_reparameterization(
    train_model: IRSimpleNet,
    deploy_model: IRSimpleNet,
    input_size: int = 128,
) -> float:
    train_model.eval()
    deploy_model.eval()
    x = torch.randn(4, train_model.num_channels, input_size, input_size)
    with torch.no_grad():
        y_train = train_model(x)
        y_deploy = deploy_model(x)
    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-4, f"Reparameterization mismatch too large: {max_diff}"
    return max_diff


def export_fp32_onnx(
    deploy_model: IRSimpleNet,
    output_path: str | Path,
    input_size: int = 128,
    metadata: Optional[Dict[str, str]] = None,
    static_shape: bool = False,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, deploy_model.num_channels, input_size, input_size)

    export_kwargs: Dict[str, object] = dict(
        input_names=["ir_image"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    if not static_shape:
        export_kwargs["dynamic_axes"] = {"ir_image": {0: "batch"}, "logits": {0: "batch"}}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(deploy_model, dummy, str(out), **export_kwargs)

    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)
    if metadata:
        for k, v in metadata.items():
            entry = onnx_model.metadata_props.add()
            entry.key = str(k)
            entry.value = str(v)
        onnx.save(onnx_model, str(out))
    return out


def build_calib_batches(
    calib_protocol: Optional[str],
    data_root: str,
    input_size: int,
    max_samples: int = 256,
) -> List[np.ndarray]:
    if calib_protocol and Path(calib_protocol).is_file():
        samples = load_unified_protocol(calib_protocol, data_root)
        rng = np.random.default_rng(42)
        indices = rng.choice(len(samples), size=min(max_samples, len(samples)), replace=False)
        batches = []
        for idx in indices:
            img = read_ir_grayscale(samples[int(idx)].ir_path)
            if img is not None:
                arr = preprocess_ir_image(img, input_size=input_size)
                batches.append(arr[np.newaxis, ...])
        if batches:
            return batches
    rng = np.random.default_rng(42)
    return [
        rng.uniform(-1.0, 1.0, size=(1, 1, input_size, input_size)).astype(np.float32)
        for _ in range(32)
    ]


def collect_final_fc_nodes(fp32_onnx: str | Path) -> List[str]:
    """Find the final Linear (Gemm/MatMul) node producing logits, optionally kept in FP32."""
    model = onnx.load(str(fp32_onnx))
    output_names = {o.name for o in model.graph.output}
    return [
        node.name
        for node in model.graph.node
        if node.name and any(o in output_names for o in node.output)
    ]


def _copy_metadata_if_missing(src_onnx: str | Path, dst_onnx: str | Path) -> None:
    src = onnx.load(str(src_onnx))
    if not src.metadata_props:
        return
    dst = onnx.load(str(dst_onnx))
    existing = {p.key for p in dst.metadata_props}
    changed = False
    for p in src.metadata_props:
        if p.key not in existing:
            entry = dst.metadata_props.add()
            entry.key = p.key
            entry.value = p.value
            changed = True
    if changed:
        onnx.save(dst, str(dst_onnx))


def quantize_onnx_model(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    quant_mode: str = "static",
    calib_batches: Optional[List[np.ndarray]] = None,
    keep_head_fp32: bool = True,
) -> Path:
    out = Path(int8_onnx)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = str(Path(tmpdir) / "prep_fp32.onnx")
        quant_pre_process(str(fp32_onnx), prep_path, skip_symbolic_shape=False)

        if quant_mode == "dynamic":
            quantize_dynamic(
                model_input=prep_path,
                model_output=str(out),
                weight_type=QuantType.QUInt8,
            )
        else:
            assert calib_batches is not None and len(calib_batches) > 0
            reader = IRCalibrationReader("ir_image", calib_batches)
            nodes_to_exclude = collect_final_fc_nodes(prep_path) if keep_head_fp32 else []
            quantize_static(
                model_input=prep_path,
                model_output=str(out),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=CalibrationMethod.Percentile,
                nodes_to_exclude=nodes_to_exclude,
            )
    _copy_metadata_if_missing(fp32_onnx, out)
    return out


def benchmark_onnx(onnx_path: str | Path, input_size: int = 128, runs: int = 50) -> float:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = np.random.randn(1, 1, input_size, input_size).astype(np.float32)
    for _ in range(10):
        sess.run(None, {"ir_image": inp})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"ir_image": inp})
    return (time.perf_counter() - t0) * 1000.0 / runs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export IRSimpleNet to FP32 & INT8 ONNX")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output-onnx", type=str, default="./output/exp_base/model_fp32.onnx")
    p.add_argument("--output-int8", type=str, default="./output/exp_base/model_int8.onnx")
    p.add_argument("--quant-mode", type=str, choices=["static", "dynamic", "none"], default="static")
    p.add_argument("--calib-protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--calib-samples", type=int, default=256)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--quantize-head", action="store_true", help="Also quantize final Linear head")
    p.add_argument("--static-shape", action="store_true", help="Export fixed [1,1,H,W] shape for edge NPUs (e.g. RKNN)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_model, cfg = load_checkpoint_model(args.checkpoint)
    input_size = int(cfg.get("input_size", 128))
    thresh = float(
        args.threshold if args.threshold is not None else cfg.get("decision_threshold", 0.5)
    )

    deploy_model = train_model.get_deploy_model()
    max_diff = verify_reparameterization(train_model, deploy_model, input_size=input_size)
    budget = summarize_edge_budget(deploy_model, input_size=input_size)
    print(
        f"[Reparam] Verified max_diff={max_diff:.2e} | "
        f"Params={budget['params_M']:.3f}M | MACs={budget['macs_M']:.1f}M"
    )

    meta = {
        "arch": str(cfg.get("arch", "ir_simple")),
        "input_size": str(input_size),
        "decision_threshold": f"{thresh:.6f}",
    }
    fp32_path = export_fp32_onnx(
        deploy_model,
        args.output_onnx,
        input_size=input_size,
        metadata=meta,
        static_shape=args.static_shape,
    )
    fp32_kb = fp32_path.stat().st_size / 1024.0
    fp32_ms = benchmark_onnx(fp32_path, input_size=input_size)
    print(f"[ONNX FP32] {fp32_path} ({fp32_kb:.1f} KB, {fp32_ms:.2f} ms/img CPU)")

    if args.quant_mode != "none":
        calib_batches = (
            build_calib_batches(
                args.calib_protocol,
                args.data_root,
                input_size=input_size,
                max_samples=args.calib_samples,
            )
            if args.quant_mode == "static"
            else None
        )
        keep_head_fp32 = not bool(args.quantize_head)
        int8_path = quantize_onnx_model(
            fp32_path,
            args.output_int8,
            quant_mode=args.quant_mode,
            calib_batches=calib_batches,
            keep_head_fp32=keep_head_fp32,
        )
        int8_kb = int8_path.stat().st_size / 1024.0
        int8_ms = benchmark_onnx(int8_path, input_size=input_size)
        head_tag = "head=FP32" if keep_head_fp32 else "head=INT8"
        print(
            f"[ONNX INT8 ({args.quant_mode}, {head_tag})] "
            f"{int8_path} ({int8_kb:.1f} KB, {int8_ms:.2f} ms/img CPU)"
        )


if __name__ == "__main__":
    main()
