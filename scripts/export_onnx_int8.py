"""Reparameterize IRSpecGeoNet, verify equivalence, export FP32 ONNX, and quantize to INT8.

Usage:
    python scripts/export_onnx_int8.py \
        --checkpoint ./output/specgeo_v1/checkpoint_best.pth \
        --output-onnx ./models/ir_specgeo_fp32.onnx \
        --output-int8 ./models/ir_specgeo_int8.onnx \
        --quant-mode static \
        --calib-protocol ./protocols/stage_a_val.txt \
        --data-root ./datasets
"""

from __future__ import annotations

import argparse
import inspect
import sys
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas_next.dataset import load_unified_protocol, read_ir_grayscale
from ir_fas_next.model import IRCompactMILNet, build_ir_next_model, summarize_edge_budget
from ir_fas_next.preprocess import preprocess_ir_image


class IRCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, batches: List[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{input_name: b} for b in batches])

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)


def load_checkpoint_model(
    checkpoint_path: str | Path,
) -> Tuple[IRCompactMILNet, Dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    model = build_ir_next_model(
        arch=str(cfg.get("arch", "ir_compact_mil")),
        num_channels=int(cfg.get("num_channels", 1)),
        num_classes=int(cfg.get("num_classes", 2)),
        width_mult=float(cfg.get("width_mult", 1.0)),
        cdc_theta=float(cfg.get("cdc_theta", 0.6)),
        mixstyle_p=0.0,
        mil_fusion_weight=float(cfg.get("mil_fusion_weight", 0.5)),
        mil_max_weight=float(cfg.get("mil_max_weight", 0.6)),
        dropout_prob=float(cfg.get("dropout", 0.3)),
        local_mil_decoupled=bool(cfg.get("local_mil_decoupled", False)),
    )
    state_dict = ckpt.get("model_state_dict", ckpt)
    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    return model, cfg


def verify_reparameterization(
    train_model: IRCompactMILNet,
    deploy_model: IRCompactMILNet,
    input_size: int = 128,
    temperature: float = 1.0,
) -> float:
    train_model.eval()
    deploy_model.eval()
    x = torch.randn(4, train_model.num_channels, input_size, input_size)
    with torch.no_grad():
        y_train = train_model(x) / float(temperature)
        y_deploy = deploy_model(x)
    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-4, f"Reparameterization mismatch too large: {max_diff}"
    return max_diff


def export_fp32_onnx(
    deploy_model: IRCompactMILNet,
    output_path: str | Path,
    input_size: int = 128,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, deploy_model.num_channels, input_size, input_size)

    export_kwargs = dict(
        input_names=["ir_image"],
        output_names=["logits"],
        dynamic_axes={"ir_image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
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
    use_clahe: bool,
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
                arr = preprocess_ir_image(img, input_size=input_size, use_clahe=use_clahe)
                batches.append(arr[np.newaxis, ...])
        if batches:
            return batches
    # Fallback synthetic calibration batches for dry-run / unit tests
    rng = np.random.default_rng(42)
    return [
        rng.uniform(-1.0, 1.0, size=(1, 1, input_size, input_size)).astype(np.float32)
        for _ in range(32)
    ]


def collect_output_head_nodes(fp32_onnx: str | Path) -> List[str]:
    """Identify tiny final logits/fusion head nodes to keep in FP32 during static INT8 quantization.

    Walks backwards from graph outputs through scalar/pooling fusion ops and stops at the final
    linear (`Gemm`/`MatMul`) and final 1x1 MIL logit `Conv`, keeping >99.98% of MACs in INT8
    while preventing 8-bit quantization ties in the high-confidence decision tail.
    """
    model = onnx.load(str(fp32_onnx))
    producer: Dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for out_name in node.output:
            producer[out_name] = node

    passthrough_ops = {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Concat",
        "Flatten",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "GlobalAveragePool",
        "GlobalMaxPool",
        "AveragePool",
        "MaxPool",
        "ReduceMean",
        "ReduceMax",
    }
    terminal_head_ops = {"Gemm", "MatMul", "Conv"}

    excluded: List[str] = []
    seen: set[str] = set()
    queue = [o.name for o in model.graph.output]
    while queue:
        tensor_name = queue.pop(0)
        node = producer.get(tensor_name)
        if node is None or not node.name or node.name in seen:
            continue
        if node.op_type in passthrough_ops:
            seen.add(node.name)
            excluded.append(node.name)
            for inp in node.input:
                if inp in producer:
                    queue.append(inp)
        elif node.op_type in terminal_head_ops:
            seen.add(node.name)
            excluded.append(node.name)
    return excluded


def quantize_onnx_model(
    fp32_onnx: str | Path,
    int8_onnx: str | Path,
    quant_mode: str = "static",
    calib_batches: Optional[List[np.ndarray]] = None,
    keep_head_fp32: bool = True,
) -> Path:
    out = Path(int8_onnx)
    out.parent.mkdir(parents=True, exist_ok=True)
    if quant_mode == "dynamic":
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(out),
            weight_type=QuantType.QUInt8,
        )
    else:
        assert calib_batches is not None and len(calib_batches) > 0
        reader = IRCalibrationReader("ir_image", calib_batches)
        nodes_to_exclude = collect_output_head_nodes(fp32_onnx) if keep_head_fp32 else []
        quantize_static(
            model_input=str(fp32_onnx),
            model_output=str(out),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.Percentile,
            nodes_to_exclude=nodes_to_exclude,
        )
    return out


def benchmark_onnx(onnx_path: str | Path, input_size: int = 128, runs: int = 30) -> float:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = np.random.randn(1, 1, input_size, input_size).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"ir_image": inp})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"ir_image": inp})
    return (time.perf_counter() - t0) * 1000.0 / runs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export IRSpecGeoNet to FP32 & INT8 ONNX")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output-onnx", type=str, default="./models/ir_specgeo_fp32.onnx")
    p.add_argument("--output-int8", type=str, default="./models/ir_specgeo_int8.onnx")
    p.add_argument("--quant-mode", type=str, choices=["static", "dynamic", "none"], default="static")
    p.add_argument("--calib-protocol", type=str, default="./protocols/stage_a_val.txt")
    p.add_argument("--data-root", type=str, default="./datasets")
    p.add_argument("--calib-samples", type=int, default=256)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument(
        "--quantize-head",
        action="store_true",
        help="Also quantize final 2-class logits/fusion head (default keeps final head in FP32)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    train_model, cfg = load_checkpoint_model(args.checkpoint)
    input_size = int(cfg.get("input_size", 128))
    use_clahe = bool(cfg.get("use_clahe", False))
    temp = float(args.temperature if args.temperature is not None else cfg.get("temperature", 1.0))
    thresh = float(
        args.threshold if args.threshold is not None else cfg.get("decision_threshold", 0.5)
    )

    deploy_model = train_model.get_deploy_model(temperature=temp)
    max_diff = verify_reparameterization(train_model, deploy_model, input_size=input_size, temperature=temp)
    budget = summarize_edge_budget(deploy_model, input_size=input_size)
    print(
        f"[Reparam] Verified max_diff={max_diff:.2e} | "
        f"Params={budget['params_M']:.3f}M | MACs={budget['macs_M']:.1f}M"
    )

    meta = {
        "arch": "ir_compact_mil",
        "input_size": str(input_size),
        "use_clahe": str(use_clahe).lower(),
        "temperature": f"{temp:.6f}",
        "decision_threshold": f"{thresh:.6f}",
    }
    fp32_path = export_fp32_onnx(deploy_model, args.output_onnx, input_size=input_size, metadata=meta)
    fp32_kb = fp32_path.stat().st_size / 1024.0
    fp32_ms = benchmark_onnx(fp32_path, input_size=input_size)
    print(f"[ONNX FP32] {fp32_path} ({fp32_kb:.1f} KB, {fp32_ms:.2f} ms/img CPU)")

    if args.quant_mode != "none":
        calib_batches = (
            build_calib_batches(
                args.calib_protocol,
                args.data_root,
                input_size=input_size,
                use_clahe=use_clahe,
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
