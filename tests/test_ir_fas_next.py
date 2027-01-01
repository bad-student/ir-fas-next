"""Unit & end-to-end tests for the simplified single-branch IRSimpleNet."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from export_onnx_int8 import (
    collect_final_fc_nodes,
    export_fp32_onnx,
    quantize_onnx_model,
    verify_reparameterization,
)
from ir_fas_next.config import IRNextConfig
from ir_fas_next.inference import IRNextONNXEngine
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.model import build_ir_next_model, summarize_edge_budget


class TestIRSimpleNet(unittest.TestCase):
    def test_forward_and_budget(self) -> None:
        model = build_ir_next_model(width_mult=1.0, cdc_theta=0.6)
        x = torch.randn(4, 1, 128, 128)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (4, 2))

        deploy = model.get_deploy_model()
        budget = summarize_edge_budget(deploy, input_size=128)
        self.assertGreater(budget["params_M"], 0.3)
        self.assertLess(budget["params_M"], 1.5)
        self.assertLess(budget["macs_M"], 170.0)

    def test_reparameterization_exact_equivalence(self) -> None:
        torch.manual_seed(0)
        for theta in (0.0, 0.6):
            model = build_ir_next_model(width_mult=1.0, cdc_theta=theta)
            model.train()
            for _ in range(3):
                _ = model(torch.randn(4, 1, 128, 128))
            model.eval()
            deploy = model.get_deploy_model()
            max_diff = verify_reparameterization(model, deploy, input_size=128)
            self.assertLess(max_diff, 1e-4)

    def test_cross_entropy_backward(self) -> None:
        model = build_ir_next_model(width_mult=0.75)
        criterion = nn.CrossEntropyLoss()
        x = torch.randn(6, 1, 128, 128)
        labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

        logits = model(x)
        loss = criterion(logits, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_base_config_loads(self) -> None:
        cfg = IRNextConfig.from_json(PROJECT_ROOT / "configs/base_cnn.json")
        self.assertEqual(cfg.arch, "ir_simple")
        self.assertEqual(cfg.input_size, 128)

    def test_iso_metrics_with_domains(self) -> None:
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.9, 0.85, 0.3, 0.95, 0.1, 0.2, 0.7, 0.05])
        attacks = ["real", "real", "real", "real", "01_e_s", "01_e_s", "02_e_b", "mask_3d"]
        domains = ["CeFA", "CeFA", "SURF", "SURF", "SURF", "SURF", "SURF", "CeFA"]
        m = compute_iso_metrics(y, scores, threshold=0.5, attack_types=attacks, domains=domains)
        self.assertAlmostEqual(m["per_domain_bpcer"]["CeFA"], 0.0)
        self.assertAlmostEqual(m["per_domain_bpcer"]["SURF"], 0.5)
        self.assertAlmostEqual(m["per_attack_apcer"]["02_e_b"], 1.0)

    def test_onnx_fp32_and_static_int8_e2e(self) -> None:
        torch.manual_seed(7)
        model = build_ir_next_model(width_mult=1.0, cdc_theta=0.6)
        model.train()
        _ = model(torch.randn(4, 1, 128, 128))
        deploy = model.get_deploy_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_path = Path(tmpdir) / "simple_fp32.onnx"
            int8_path = Path(tmpdir) / "simple_int8.onnx"
            export_fp32_onnx(
                deploy,
                fp32_path,
                input_size=128,
                metadata={"input_size": "128", "decision_threshold": "0.5"},
            )
            fc_nodes = collect_final_fc_nodes(fp32_path)
            self.assertEqual(len(fc_nodes), 1)

            calib = [
                np.random.uniform(-1.0, 1.0, size=(1, 1, 128, 128)).astype(np.float32)
                for _ in range(16)
            ]
            quantize_onnx_model(
                fp32_path, int8_path, quant_mode="static", calib_batches=calib, keep_head_fp32=True
            )

            eng_fp32 = IRNextONNXEngine(fp32_path)
            eng_int8 = IRNextONNXEngine(int8_path)
            x_np = np.random.uniform(-1.0, 1.0, size=(2, 1, 128, 128)).astype(np.float32)
            with torch.no_grad():
                pt_logits = deploy(torch.from_numpy(x_np)).numpy()
                pt_shift = pt_logits - pt_logits.max(axis=1, keepdims=True)
                pt_prob = np.exp(pt_shift)[:, 0] / np.exp(pt_shift).sum(axis=1)

            fp32_prob = eng_fp32.predict_batch(x_np)
            int8_prob = eng_int8.predict_batch(x_np)
            self.assertLess(float(np.max(np.abs(pt_prob - fp32_prob))), 1e-4)
            self.assertTrue(np.all(np.isfinite(int8_prob)))
            self.assertTrue(np.all((int8_prob >= 0.0) & (int8_prob <= 1.0)))

    def test_static_shape_onnx_auto_chunking_and_metadata(self) -> None:
        torch.manual_seed(11)
        deploy = build_ir_next_model(width_mult=1.0, cdc_theta=0.6).get_deploy_model()

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_path = Path(tmpdir) / "static_fp32.onnx"
            int8_path = Path(tmpdir) / "static_int8.onnx"
            export_fp32_onnx(
                deploy,
                fp32_path,
                input_size=128,
                metadata={"input_size": "128", "decision_threshold": "0.73"},
                static_shape=True,
            )
            calib = [
                np.random.uniform(-1.0, 1.0, size=(1, 1, 128, 128)).astype(np.float32)
                for _ in range(8)
            ]
            quantize_onnx_model(
                fp32_path, int8_path, quant_mode="static", calib_batches=calib, keep_head_fp32=True
            )

            eng_fp32 = IRNextONNXEngine(fp32_path)
            eng_int8 = IRNextONNXEngine(int8_path)
            self.assertEqual(eng_fp32.fixed_batch_size, 1)
            self.assertEqual(eng_int8.fixed_batch_size, 1)
            self.assertAlmostEqual(eng_int8.threshold, 0.73, places=4)

            # Passing batch=3 into a fixed batch=1 model must auto-chunk without error
            x_np = np.random.uniform(-1.0, 1.0, size=(3, 1, 128, 128)).astype(np.float32)
            with torch.no_grad():
                pt_logits = deploy(torch.from_numpy(x_np)).numpy()
                pt_shift = pt_logits - pt_logits.max(axis=1, keepdims=True)
                pt_prob = np.exp(pt_shift)[:, 0] / np.exp(pt_shift).sum(axis=1)

            fp32_prob = eng_fp32.predict_batch(x_np)
            int8_prob = eng_int8.predict_batch(x_np)
            self.assertEqual(fp32_prob.shape, (3,))
            self.assertEqual(int8_prob.shape, (3,))
            self.assertLess(float(np.max(np.abs(pt_prob - fp32_prob))), 1e-4)
            self.assertTrue(np.all(np.isfinite(int8_prob)))
            self.assertEqual(eng_fp32.predict_batch(x_np[:0]).shape, (0,))


if __name__ == "__main__":
    unittest.main()
