"""Minimal pure-CNN single-branch IR classifier for convolution block experiments.

Architecture (128x128 grayscale -> 2-class logits: 0=Real, 1=Spoof):
    Stem   : 128 -> 64  (3x3 Conv or RepCDC2d)
    Stage 1:  64 -> 32  (3x InvertedResidualBlock, 3x3 DW / DW-CDC)
    Stage 2:  32 -> 16  (4x InvertedResidualBlock, 3x3 DW / DW-CDC)
    Stage 3:  16 ->  8  (4x InvertedResidualBlock, 5x5 DW)
    Head   :   8 ->  1  (GlobalAvgPool -> Dropout -> Linear)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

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
    """Single-branch Central Difference Convolution (folds into nn.Conv2d at deploy)."""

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


class InvertedResidualBlock(nn.Module):
    """Standard MBConv block: 1x1 expand -> kxk DW (or DW-CDC) -> 1x1 project + residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
        expand_ratio: float = 3.0,
        use_cdc: bool = False,
        cdc_theta: float = 0.6,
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
            nn.Conv2d(mid, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return (x + out) if self.use_residual else out


class IRSimpleNet(nn.Module):
    """Clean single-branch CNN classifier (0 = Real, 1 = Spoof)."""

    def __init__(
        self,
        num_channels: int = 1,
        num_classes: int = 2,
        width_mult: float = 1.0,
        cdc_theta: float = 0.6,
        dropout_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.width_mult = float(width_mult)
        self.cdc_theta = float(cdc_theta)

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
                use_cdc=use_cdc, cdc_theta=cdc_theta,
            ),
        )

        # Stage 1: 64 -> 32
        self.stage1 = nn.Sequential(
            InvertedResidualBlock(c_stem, c_s1, stride=2, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s1, c_s1, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s1, c_s1, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
        )

        # Stage 2: 32 -> 16
        self.stage2 = nn.Sequential(
            InvertedResidualBlock(c_s1, c_s2, stride=2, kernel_size=3, expand_ratio=3.5, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
            InvertedResidualBlock(c_s2, c_s2, stride=1, kernel_size=3, expand_ratio=3.0, use_cdc=use_cdc, cdc_theta=cdc_theta),
        )

        # Stage 3: 16 -> 8 (5x5 DW large kernel)
        self.stage3 = nn.Sequential(
            InvertedResidualBlock(c_s2, c_s3, stride=2, kernel_size=5, expand_ratio=3.5),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0),
            InvertedResidualBlock(c_s3, c_s3, stride=1, kernel_size=5, expand_ratio=3.0),
        )

        # Classification Head: 8x8 -> 1x1 -> 2 logits
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc = nn.Linear(c_s3, num_classes, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))

    def reparameterize_for_deploy(self) -> "IRSimpleNet":
        """Fold all RepCDC2d modules into standard nn.Conv2d."""
        self.eval()
        for module in self.modules():
            if isinstance(module, RepCDC2d):
                module.reparameterize()
        return self

    def get_deploy_model(self) -> "IRSimpleNet":
        deploy_model = copy.deepcopy(self).cpu()
        deploy_model.reparameterize_for_deploy()
        return deploy_model


def build_ir_next_model(
    arch: str = "ir_simple",
    num_channels: int = 1,
    num_classes: int = 2,
    width_mult: float = 1.0,
    cdc_theta: float = 0.6,
    dropout_prob: float = 0.2,
) -> IRSimpleNet:
    arch_norm = arch.strip().lower()
    if arch_norm != "ir_simple":
        raise ValueError(f"Unsupported arch={arch!r}, expected 'ir_simple'")
    return IRSimpleNet(
        num_channels=num_channels,
        num_classes=num_classes,
        width_mult=width_mult,
        cdc_theta=cdc_theta,
        dropout_prob=dropout_prob,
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
