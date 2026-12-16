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
    collect_output_head_nodes,
    export_fp32_onnx,
    quantize_onnx_model,
    verify_reparameterization,
)
from ir_fas_next.config import IRNextConfig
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
        comp, patch_mask = _synthesize_partial_cutout(spoof, real, rng, patch_grid=16, is_spoof=True)
        self.assertEqual(comp.shape, (128, 128))
        self.assertEqual(patch_mask.shape, (16, 16))
        self.assertGreater(float(patch_mask.sum()), 0.0)
        self.assertLess(float(patch_mask.sum()), 256.0)

        # Symmetric Real-on-Real eye blending must keep patch_mask all zeros
        comp_r, patch_mask_r = _synthesize_partial_cutout(real, real, rng, patch_grid=16, is_spoof=False)
        self.assertEqual(comp_r.shape, (128, 128))
        self.assertEqual(float(patch_mask_r.sum()), 0.0)

    def test_masked_patch_loss_ignores_invalid_patches(self) -> None:
        criterion = IRCompactLoss()
        logits = torch.randn(4, 2, requires_grad=True)
        patch_map = torch.randn(4, 1, 16, 16, requires_grad=True)
        bag_logit = torch.randn(4, 1, requires_grad=True)
        labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        patch_mask = torch.ones(4, 1, 16, 16)
        # Mask out samples 1 and 3 completely (simulating pre-cutout 04/05/06)
        patch_valid = torch.zeros(4, 1, 16, 16)
        patch_valid[0, :, 4:12, 4:12] = 1.0
        patch_valid[2, :, 4:12, 4:12] = 1.0

        loss, stats = criterion(
            {"logits": logits, "patch_spoof_map": patch_map, "bag_spoof_logit": bag_logit},
            labels,
            patch_spoof_mask=patch_mask,
            patch_valid_mask=patch_valid,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats["loss_patch"], 0.0)
        loss.backward()
        # Masked-out samples and background corners must receive exact zero gradient
        self.assertEqual(float(patch_map.grad[1].abs().max().item()), 0.0)
        self.assertEqual(float(patch_map.grad[3].abs().max().item()), 0.0)
        self.assertEqual(float(patch_map.grad[0, :, 0, 0].abs().item()), 0.0)
        self.assertGreater(float(patch_map.grad[0, :, 8, 8].abs().item()), 0.0)

        # Edge case: all-zero valid mask in batch should remain finite without NaN
        loss_zero, stats_zero = criterion(
            {"logits": logits.detach(), "patch_spoof_map": patch_map.detach(), "bag_spoof_logit": bag_logit.detach()},
            labels,
            patch_spoof_mask=patch_mask,
            patch_valid_mask=torch.zeros_like(patch_valid),
        )
        self.assertTrue(torch.isfinite(loss_zero))
        self.assertEqual(stats_zero["loss_patch"], 0.0)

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
            excluded = collect_output_head_nodes(fp32_path)
            self.assertGreater(len(excluded), 0)
            self.assertTrue(any("global_cls" in n for n in excluded))
            self.assertFalse(any("stage3" in n or "stem" in n for n in excluded))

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

    def test_ablation_b_config_and_bce_smoothing(self) -> None:
        cfg = IRNextConfig.from_json(PROJECT_ROOT / "configs/ablation_b.json")
        self.assertAlmostEqual(cfg.label_smoothing, 0.002)
        self.assertAlmostEqual(cfg.bce_smoothing, 0.01)
        crit = IRCompactLoss(label_smoothing=cfg.label_smoothing, bce_smoothing=cfg.bce_smoothing)
        self.assertAlmostEqual(crit.label_smoothing, 0.002)
        self.assertAlmostEqual(crit.bce_smoothing, 0.01)

    def test_ablation_c_decoupled_mil_strict_spatial_locality_and_onnx(self) -> None:
        cfg = IRNextConfig.from_json(PROJECT_ROOT / "configs/ablation_c.json")
        self.assertTrue(cfg.local_mil_decoupled)

        torch.manual_seed(123)
        model = build_ir_next_model(width_mult=1.0, local_mil_decoupled=True)
        model.eval()

        # Perturbing bottom-right corner (96:128, 96:128) must have EXACT zero effect on top-left patches (0:4, 0:4)
        x1 = torch.randn(1, 1, 128, 128)
        x2 = x1.clone()
        x2[:, :, 96:, 96:] = x2[:, :, 96:, 96:] + 5.0
        with torch.no_grad():
            pm1 = model(x1, return_details=True)["patch_spoof_map"]
            pm2 = model(x2, return_details=True)["patch_spoof_map"]
        top_left_diff = float((pm1[:, :, :4, :4] - pm2[:, :, :4, :4]).abs().max().item())
        bottom_right_diff = float((pm1[:, :, 12:, 12:] - pm2[:, :, 12:, 12:]).abs().max().item())
        self.assertEqual(top_left_diff, 0.0)
        self.assertGreater(bottom_right_diff, 1e-4)

        # Reparameterization + ONNX FP32 + head=FP32 static INT8 must all work identically
        deploy = model.get_deploy_model(temperature=1.5)
        max_diff = verify_reparameterization(model, deploy, input_size=128, temperature=1.5)
        self.assertLess(max_diff, 1e-4)
        budget = summarize_edge_budget(deploy, input_size=128)
        self.assertLess(budget["params_M"], 1.2)
        self.assertLess(budget["macs_M"], 160.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            fp32_path = Path(tmpdir) / "c_fp32.onnx"
            int8_path = Path(tmpdir) / "c_int8.onnx"
            export_fp32_onnx(deploy, fp32_path, input_size=128)
            excluded = collect_output_head_nodes(fp32_path)
            self.assertTrue(any("global_cls" in n for n in excluded))
            calib = [
                np.random.uniform(-1.0, 1.0, size=(1, 1, 128, 128)).astype(np.float32)
                for _ in range(8)
            ]
            quantize_onnx_model(fp32_path, int8_path, quant_mode="static", calib_batches=calib, keep_head_fp32=True)
            eng = IRNextONNXEngine(int8_path)
            probs = eng.predict_batch(x1.numpy())
            self.assertEqual(probs.shape, (1,))
            self.assertTrue(np.all(np.isfinite(probs)))


if __name__ == "__main__":
    unittest.main()
