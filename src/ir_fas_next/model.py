"""IRCompactMILNet: Clean, pure-CNN, static-INT8-friendly IR Face Anti-Spoofing architecture.

Designed around 3 orthogonal, zero-redundancy principles targeting the exact
failure modes observed on CeFA + CASIA-SURF:

1. RepCDC2d in early stages (Stem + Stage 1 + Stage 2):
   - Illumination-invariant local gradient extraction during training.
   - Algebraically folds into plain nn.Conv2d at deploy time (zero extra FLOPs).
2. IRMixStyle (training-only, zero deploy cost):
   - Random channel-wise style mixing across samples in Stage 1 & Stage 2
     to close the CeFA <-> SURF IR sensor domain gap.
3. Pure-CNN Large-Kernel Stage 3 (5x5 DW at 8x8) + Decoupled Local 16x16 PatchMILHead:
   - 5x5 depthwise convolutions at 8x8 provide wide cross-region context without
     INT8-sensitive MHSA/Softmax ops.
   - When `local_mil_decoupled=True` (v3 default), PatchMILHead taps pure RepCDC
     features after Stage 2[1] (strict 51x51 local RF, zero upstream global SE),
     aggregating via `0.5 * GlobalMaxPool + 0.5 * GlobalAvgPool` to catch partial
     cutout masks (01_e_s / 02_e_b) without global 3D curvature interference.
   - 100% pure Conv + BN + ReLU6 + Hardsigmoid + Pool + Linear -> clean static INT8
     (with tiny final 14-node logits/fusion head kept in FP32 to prevent tail ties).
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_divisible(v: float, divisor: int = 16, min_value: Optional[int] = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


class RepCDC2d(nn.Module):
    """Re-parameterizable Central Difference Convolution (CVPR 2020 CDCN).

    Folds into a standard nn.Conv2d at deploy time with zero extra FLOPs.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
        bias: bool = False,
        theta: float = 0.6,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.theta = float(theta)
        self.deployed = False
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )

    def _effective_weight(self) -> torch.Tensor:
        w = self.conv.weight
        if self.theta <= 0.0 or self.kernel_size == 1:
            return w
        c = self.kernel_size // 2
        w_diff = torch.zeros_like(w)
        w_diff[:, :, c, c] = self.theta * w.sum(dim=(2, 3))
        return w - w_diff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.conv(x)
        return F.conv2d(
            x,
            self._effective_weight(),
            self.conv.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
        )

    @torch.no_grad()
    def reparameterize(self) -> nn.Conv2d:
        if not self.deployed:
            self.conv.weight.copy_(self._effective_weight().detach().clone())
            self.deployed = True
        return self.conv


class IRMixStyle(nn.Module):
    """Training-only channel-wise MixStyle (ICLR 2021). Exact identity at eval/deploy."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.p <= 0.0 or x.size(0) < 2:
            return x
        if torch.rand(1, device=x.device).item() > self.p:
            return x
        b = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True)
        sig = (x.var(dim=(2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        x_norm = (x - mu) / sig
        lam = (
            torch.distributions.Beta(self.alpha, self.alpha)
            .sample((b, 1, 1, 1))
            .to(device=x.device, dtype=x.dtype)
        )
        perm = torch.randperm(b, device=x.device)
        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


class HSEModule(nn.Module):
    """INT8-friendly Squeeze-and-Excitation (ReLU6 + Hardsigmoid)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, _make_divisible(channels / reduction, divisor=8, min_value=8))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.act = nn.ReLU6(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.gate = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))


class InvertedResidualBlock(nn.Module):
    """Clean INT8-friendly Inverted Residual block (ReLU6, optional RepCDC, optional HSE)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
        expand_ratio: float = 3.0,
        use_cdc: bool = False,
        cdc_theta: float = 0.6,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        mid = _make_divisible(in_channels * expand_ratio, divisor=16)
        pad = kernel_size // 2
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: List[nn.Module] = []
        if mid != in_channels:
            layers.extend([
                nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=True),
            ])

        dw: nn.Module = (
            RepCDC2d(
                mid, mid, kernel_size=kernel_size, stride=stride, padding=pad,
                groups=mid, bias=False, theta=cdc_theta,
            )
            if (use_cdc and cdc_theta > 0.0)
            else nn.Conv2d(
                mid, mid, kernel_size=kernel_size, stride=stride, padding=pad,
                groups=mid, bias=False,
            )
        )
        layers.extend([
            dw,
            nn.BatchNorm2d(mid),
            nn.ReLU6(inplace=True),
        ])
        self.conv_expand_dw = nn.Sequential(*layers)
        self.se: Optional[HSEModule] = HSEModule(mid) if use_se else None
        self.project = nn.Sequential(
            nn.Conv2d(mid, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_expand_dw(x)
        if self.se is not None:
            h = self.se(h)
        h = self.project(h)
        return (x + h) if self.use_residual else h


class PatchMILHead(nn.Module):
    """Active-at-inference 16x16 local Patch-Level MIL spoof detector on Stage 2.

    At 16x16 resolution, each spatial cell has a genuinely local receptive field
    (skin patch vs paper patch) rather than global face identity.
    """

    def __init__(
        self,
        in_channels: int,
        mil_max_weight: float = 0.5,
        dropout_prob: float = 0.25,
    ) -> None:
        super().__init__()
        if not (0.0 <= mil_max_weight <= 1.0):
            raise ValueError(f"mil_max_weight must be in [0, 1], got {mil_max_weight}")
        self.mil_max_weight = float(mil_max_weight)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.Dropout2d(p=dropout_prob),
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
        )
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        patch_map = self.net(x)  # [B, 1, 16, 16]
        s_max = self.gmp(patch_map).flatten(1)
        s_avg = self.gap(patch_map).flatten(1)
        bag_logit = self.mil_max_weight * s_max + (1.0 - self.mil_max_weight) * s_avg
        return patch_map, bag_logit


class IRCompactMILNet(nn.Module):
    """Compact pure-CNN IR FAS backbone with active 16x16 Patch-MIL head.

    Label convention:
        - logits[:, 0] : Real (Bona Fide)
        - logits[:, 1] : Spoof (Presentation Attack)
    """

    def __init__(
        self,
        num_channels: int = 1,
        num_classes: int = 2,
        width_mult: float = 1.0,
        cdc_theta: float = 0.6,
        mixstyle_p: float = 0.5,
        mixstyle_alpha: float = 0.1,
        mil_fusion_weight: float = 0.5,
        mil_max_weight: float = 0.6,
        dropout_prob: float = 0.3,
        local_mil_decoupled: bool = False,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.width_mult = float(width_mult)
        self.cdc_theta = float(cdc_theta)
        self.mil_fusion_weight = float(mil_fusion_weight)
        self.mil_max_weight = float(mil_max_weight)
        self.local_mil_decoupled = bool(local_mil_decoupled)

        c_stem = _make_divisible(32 * width_mult, divisor=16)
        c_s1 = _make_divisible(48 * width_mult, divisor=16)
        c_s2 = _make_divisible(96 * width_mult, divisor=16)
        c_s3 = _make_divisible(160 * width_mult, divisor=16)

        use_cdc = self.cdc_theta > 0.0
        stem_conv: nn.Module = (
            RepCDC2d(num_channels, c_stem, kernel_size=3, stride=2, padding=1, bias=False, theta=cdc_theta)
            if use_cdc
            else nn.Conv2d(num_channels, c_stem, kernel_size=3, stride=2, padding=1, bias=False)
        )
        # Stem: 128 -> 64
        self.stem = nn.Sequential(
            stem_conv,
            nn.BatchNorm2d(c_stem),
            nn.ReLU6(inplace=True),
            InvertedResidualBlock(
                c_stem, c_stem, stride=1, kernel_size=3, expand_ratio=1.0,
                use_cdc=use_cdc, cdc_theta=cdc_theta, use_se=False,
            ),
        )

        # Stage 1: 64 -> 32 (omit global SE when local_mil_decoupled=True so MIL stays strictly local)
        self.stage1 = nn.Sequential(
            InvertedResidualBlock(c_stem, c_s1, stride=2, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s1, c_s1, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(
                c_s1,
                c_s1,
                stride=1,
                kernel_size=3,
                expand_ratio=3.0,
                use_cdc=use_cdc,
                cdc_theta=cdc_theta,
                use_se=(not self.local_mil_decoupled),
            ),
        )
        self.mixstyle1 = IRMixStyle(p=mixstyle_p, alpha=mixstyle_alpha)

        # Stage 2: 32 -> 16
        self.stage2 = nn.Sequential(
            InvertedResidualBlock(c_s1, c_s2, stride=2, kernel_size=3, expand_ratio=3.5, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_se=True),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_se=True),
        )
        self.mixstyle2 = IRMixStyle(p=mixstyle_p, alpha=mixstyle_alpha)

        # Stage 3: 16 -> 8 (5x5 DW large kernels for cross-region facial context, pure CNN)
        self.stage3 = nn.Sequential(
            InvertedResidualBlock(c_s2, c_s3, stride=2, kernel_size=5, expand_ratio=3.5),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0, use_se=True),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0, use_se=True),
        )

        # Branch A: Global Semantic Head (GAP + GMP)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.global_cls = nn.Linear(c_s3 * 2, num_classes, bias=True)

        # Branch B: Active-at-Inference 16x16 Local Patch-MIL Head on Stage 2
        self.patch_mil_head = PatchMILHead(
            in_channels=c_s2, mil_max_weight=mil_max_weight, dropout_prob=min(0.3, dropout_prob)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.out_channels == 1:
                    nn.init.normal_(m.weight, std=0.01)
                else:
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(
        self, x: torch.Tensor, return_details: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.stem(x)
        x = self.mixstyle1(self.stage1(x))
        if self.local_mil_decoupled:
            # Tap local 16x16 RepCDC features BEFORE stage2[2]/stage2[3] global SE blocks (strict RF=51x51)
            feat_s2_local = self.stage2[1](self.stage2[0](x))
            feat_s2 = self.mixstyle2(self.stage2[3](self.stage2[2](feat_s2_local)))
            mil_in = feat_s2_local
        else:
            feat_s2 = self.mixstyle2(self.stage2(x))  # [B, c_s2, 16, 16]
            mil_in = feat_s2
        feat_s3 = self.stage3(feat_s2)            # [B, c_s3, 8, 8]

        # Global branch
        g = torch.cat([self.gap(feat_s3).flatten(1), self.gmp(feat_s3).flatten(1)], dim=1)
        global_logits = self.global_cls(self.dropout(g))

        # Local 16x16 Patch-MIL branch (always active!)
        patch_map, bag_spoof_logit = self.patch_mil_head(mil_in)
        mil_2cls = torch.cat([-0.5 * bag_spoof_logit, 0.5 * bag_spoof_logit], dim=1)

        final_logits = global_logits + self.mil_fusion_weight * mil_2cls

        if not torch.jit.is_tracing() and (self.training or return_details):
            return {
                "logits": final_logits,
                "global_logits": global_logits,
                "mil_2cls": mil_2cls,
                "patch_spoof_map": patch_map,
                "bag_spoof_logit": bag_spoof_logit,
            }
        return final_logits

    def reparameterize_for_deploy(self, temperature: float = 1.0) -> "IRCompactMILNet":
        """Fold RepCDC2d into standard nn.Conv2d and fold optional temperature."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.eval()
        for module in self.modules():
            if isinstance(module, RepCDC2d):
                module.reparameterize()

        if temperature != 1.0:
            inv_t = 1.0 / float(temperature)
            with torch.no_grad():
                self.global_cls.weight.mul_(inv_t)
                if self.global_cls.bias is not None:
                    self.global_cls.bias.mul_(inv_t)
                last_conv = self.patch_mil_head.net[-1]
                if isinstance(last_conv, nn.Conv2d):
                    last_conv.weight.mul_(inv_t)
                    if last_conv.bias is not None:
                        last_conv.bias.mul_(inv_t)
        return self

    def get_deploy_model(self, temperature: float = 1.0) -> "IRCompactMILNet":
        deploy_model = copy.deepcopy(self).cpu()
        deploy_model.reparameterize_for_deploy(temperature=temperature)
        return deploy_model


def build_ir_next_model(
    arch: str = "ir_compact_mil",
    num_channels: int = 1,
    num_classes: int = 2,
    width_mult: float = 1.0,
    cdc_theta: float = 0.6,
    mixstyle_p: float = 0.5,
    mixstyle_alpha: float = 0.1,
    mil_fusion_weight: float = 0.5,
    mil_max_weight: float = 0.6,
    dropout_prob: float = 0.3,
    local_mil_decoupled: bool = False,
) -> IRCompactMILNet:
    arch_norm = arch.strip().lower()
    if arch_norm != "ir_compact_mil":
        raise ValueError(f"Unsupported arch={arch!r}, expected 'ir_compact_mil'")
    return IRCompactMILNet(
        num_channels=num_channels,
        num_classes=num_classes,
        width_mult=width_mult,
        cdc_theta=cdc_theta,
        mixstyle_p=mixstyle_p,
        mixstyle_alpha=mixstyle_alpha,
        mil_fusion_weight=mil_fusion_weight,
        mil_max_weight=mil_max_weight,
        dropout_prob=dropout_prob,
        local_mil_decoupled=local_mil_decoupled,
    )


def summarize_edge_budget(model: nn.Module, input_size: int = 128) -> Dict[str, float]:
    """Count parameters and Conv2d/Linear MACs."""
    total_params = sum(p.numel() for p in model.parameters())
    macs = 0

    def hook_fn(mod: nn.Module, inp, out):
        nonlocal macs
        if isinstance(mod, nn.Conv2d) and isinstance(out, torch.Tensor):
            _, cout, hout, wout = out.shape
            kh, kw = mod.kernel_size
            cin_per_group = mod.in_channels // mod.groups
            macs += cout * hout * wout * cin_per_group * kh * kw
        elif isinstance(mod, RepCDC2d) and not mod.deployed and isinstance(out, torch.Tensor):
            _, cout, hout, wout = out.shape
            k = mod.kernel_size
            cin_per_group = mod.conv.in_channels // mod.groups
            macs += cout * hout * wout * cin_per_group * k * k
        elif isinstance(mod, nn.Linear) and isinstance(out, torch.Tensor):
            macs += mod.in_features * mod.out_features

    handles = [m.register_forward_hook(hook_fn) for m in model.modules()]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, getattr(model, "num_channels", 1), input_size, input_size)
        model(dummy)
    for h in handles:
        h.remove()
    if was_training:
        model.train()

    return {
        "params": float(total_params),
        "params_M": total_params / 1e6,
        "macs": float(macs),
        "macs_M": macs / 1e6,
    }
