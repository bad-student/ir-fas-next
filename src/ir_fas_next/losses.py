"""Clean 2-term loss for IRCompactMILNet: Classification CE + Patch/MIL BCE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class IRCompactLoss(nn.Module):
    """Joint Classification + Masked 16x16 Patch & Bag MIL BCE loss."""

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_mil: float = 0.5,
        label_smoothing: float = 0.02,
        bce_smoothing: float = 0.05,
        spoof_class_weight: float = 1.2,
    ) -> None:
        super().__init__()
        self.lambda_cls = float(lambda_cls)
        self.lambda_mil = float(lambda_mil)
        self.label_smoothing = float(label_smoothing)
        self.bce_smoothing = float(bce_smoothing)
        self.register_buffer(
            "class_weights",
            torch.tensor([1.0, float(spoof_class_weight)], dtype=torch.float32),
        )
        self.bce = nn.BCEWithLogitsLoss()

    def _smooth_bce_target(self, target: torch.Tensor) -> torch.Tensor:
        if self.bce_smoothing <= 0.0:
            return target
        eps = self.bce_smoothing
        return target * (1.0 - eps) + 0.5 * eps

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        patch_spoof_mask: Optional[torch.Tensor] = None,
        patch_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        loss_cls = F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )
        total = self.lambda_cls * loss_cls

        loss_patch_val = 0.0
        loss_bag_val = 0.0
        if self.lambda_mil > 0.0:
            mil_loss = logits.new_tensor(0.0)
            patch_map = outputs.get("patch_spoof_map")
            if patch_map is not None and patch_spoof_mask is not None:
                target_mask = patch_spoof_mask
                if patch_map.shape[-2:] != target_mask.shape[-2:]:
                    target_mask = F.interpolate(
                        target_mask, size=patch_map.shape[-2:], mode="nearest"
                    )
                smooth_target = self._smooth_bce_target(target_mask)
                if patch_valid_mask is not None:
                    valid_mask = patch_valid_mask
                    if patch_map.shape[-2:] != valid_mask.shape[-2:]:
                        valid_mask = F.interpolate(
                            valid_mask, size=patch_map.shape[-2:], mode="nearest"
                        )
                    valid_mask = valid_mask.to(dtype=patch_map.dtype)
                    valid_sum = valid_mask.sum()
                    if float(valid_sum.detach().item()) > 1e-6:
                        bce_map = F.binary_cross_entropy_with_logits(
                            patch_map, smooth_target, reduction="none"
                        )
                        lp = (bce_map * valid_mask).sum() / valid_sum
                    else:
                        lp = logits.new_tensor(0.0)
                else:
                    lp = self.bce(patch_map, smooth_target)
                mil_loss = mil_loss + 0.5 * lp
                loss_patch_val = float(lp.detach().item())

            bag_logit = outputs.get("bag_spoof_logit")
            if bag_logit is not None:
                lb = self.bce(bag_logit, self._smooth_bce_target(labels.float().unsqueeze(1)))
                mil_loss = mil_loss + 0.5 * lb
                loss_bag_val = float(lb.detach().item())

            total = total + self.lambda_mil * mil_loss

        return total, {
            "loss_total": float(total.detach().item()),
            "loss_cls": float(loss_cls.detach().item()),
            "loss_patch": loss_patch_val,
            "loss_bag": loss_bag_val,
        }
