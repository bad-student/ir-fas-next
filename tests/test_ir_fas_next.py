"""Unit & end-to-end tests for IR-FAS-Next (IRCompactMILNet)."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from export_onnx_int8 import (
    export_fp32_onnx,
    quantize_onnx_model,
    verify_reparameterization,
)
from ir_fas_next.dataset import _synthesize_partial_cutout
from ir_fas_next.inference import IRNextONNXEngine
from ir_fas_next.losses import IRCompactLoss
from ir_fas_next.metrics import compute_iso_metrics
from ir_fas_next.model import build_ir_next_model, summarize_edge_budget


class TestIRCompactMILNet(unittest.TestCase):
    def test_forward_and_budget(self) -> None:
        model = build_ir_next_model(width_mult=1.0)
        model.train()
        x = torch.randn(4, 1, 128, 128)
        out = model(x)
        self.assertIsInstance(out, dict)
        self.assertEqual(tuple(out["logits"].shape), (4, 2))
        self.assertEqual(tuple(out["patch_spoof_map"].shape), (4, 1, 16, 16))
        self.assertEqual(tuple(out["bag_spoof_logit"].shape), (4, 1))

        deploy = model.get_deploy_model()
        budget = summarize_edge_budget(deploy, input_size=128)
        self.assertGreater(budget["params_M"], 0.4)
        self.assertLess(budget["params_M"], 1.5)
        self.assertLess(budget["macs_M"], 160.0)

    def test_reparameterization_exact_equivalence(self) -> None:
        torch.manual_seed(0)
        model = build_ir_next_model(width_mult=1.0)
        model.train()
        for _ in range(3):
            _ = model(torch.randn(4, 1, 128, 128))
        model.eval()

        for temp in (1.0, 1.75):
            deploy = model.get_deploy_model(temperature=temp)
            max_diff = verify_reparameterization(model, deploy, input_size=128, temperature=temp)
            self.assertLess(max_diff, 1e-4)

    def test_loss_backward(self) -> None:
        model = build_ir_next_model(width_mult=0.75)
        criterion = IRCompactLoss()
        x = torch.randn(6, 1, 128, 128)
        labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        patch_mask = torch.randint(0, 2, (6, 1, 16, 16)).float()

        outputs = model(x, return_details=True)
        loss, stats = criterion(outputs, labels, patch_spoof_mask=patch_mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for key in ("loss_total", "loss_cls", "loss_patch", "loss_bag"):
            self.assertIn(key, stats)

    def test_partial_cutout_synthesis(self) -> None:
        rng = random.Random(42)
        spoof = np.full((128, 128), 180, dtype=np.uint8)
        real = np.full((128, 128), 110, dtype=np.uint8)
        comp, patch_mask = _synthesize_partial_cutout(spoof, real, rng, patch_grid=16)
        self.assertEqual(comp.shape, (128, 128))
        self.assertEqual(patch_mask.shape, (16, 16))
        self.assertGreater(float(patch_mask.sum()), 0.0)
        self.assertLess(float(patch_mask.sum()), 256.0)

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
        model = build_ir_next_model(width_mult=1.0)
        model.train()
        _ = model(torch.randn(4, 1, 128, 128))
        deploy = model.get_deploy_model(temperature=1.2)

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_path = Path(tmpdir) / "compact_fp32.onnx"
            int8_path = Path(tmpdir) / "compact_int8.onnx"
            export_fp32_onnx(
                deploy,
                fp32_path,
                input_size=128,
                metadata={"input_size": "128", "decision_threshold": "0.5", "use_clahe": "false"},
            )
            calib = [
                np.random.uniform(-1.0, 1.0, size=(1, 1, 128, 128)).astype(np.float32)
                for _ in range(16)
            ]
            quantize_onnx_model(fp32_path, int8_path, quant_mode="static", calib_batches=calib)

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


if __name__ == "__main__":
    unittest.main()
