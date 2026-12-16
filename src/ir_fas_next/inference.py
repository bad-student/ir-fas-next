"""Lightweight PyTorch-free ONNX Runtime edge inference engine for IR-FAS-Next."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort

from ir_fas_next.preprocess import preprocess_ir_image


def _softmax_real_prob(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return probs[:, 0]


class IRNextONNXEngine:
    """Single-image / batch ONNX Runtime inference engine for IRSpecGeoNet."""

    def __init__(
        self,
        onnx_path: str | Path,
        threshold: Optional[float] = None,
        num_threads: int = 2,
    ) -> None:
        self.onnx_path = str(onnx_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(num_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.log_severity_level = 3
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.input_size = int(meta.get("input_size", 128))
        self.use_clahe = meta.get("use_clahe", "false").lower() == "true"
        self.threshold = (
            float(threshold)
            if threshold is not None
            else float(meta.get("decision_threshold", 0.5))
        )
        self.metadata = dict(meta)

    def predict_batch(self, batch_nchw: np.ndarray) -> np.ndarray:
        """Run inference on float32 [N, 1, H, W] and return P(Real) array of shape [N]."""
        logits = self.session.run(
            [self.output_name], {self.input_name: batch_nchw.astype(np.float32)}
        )[0]
        return _softmax_real_prob(logits)

    def predict_image(self, ir_gray: np.ndarray) -> Dict[str, object]:
        t0 = time.perf_counter()
        tensor = preprocess_ir_image(
            ir_gray, input_size=self.input_size, use_clahe=self.use_clahe
        )[np.newaxis, ...]
        real_prob = float(self.predict_batch(tensor)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        is_real = real_prob >= self.threshold
        return {
            "is_real": bool(is_real),
            "label": "real" if is_real else "spoof",
            "real_prob": real_prob,
            "spoof_prob": 1.0 - real_prob,
            "threshold": self.threshold,
            "latency_ms": round(elapsed_ms, 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="IR-FAS-Next ONNX edge inference")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--image", type=str, required=True, help="Path to IR image")
    parser.add_argument("--threshold", type=float, default=None, help="Override P(Real) threshold")
    parser.add_argument("--threads", type=int, default=2, help="ORT CPU threads")
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {args.image}")
    engine = IRNextONNXEngine(args.onnx, threshold=args.threshold, num_threads=args.threads)
    res = engine.predict_image(img)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
