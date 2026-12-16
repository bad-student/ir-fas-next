"""Configuration management for IR-FAS-Next (IRCompactMILNet)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class IRNextConfig:
    # Architecture
    arch: str = "ir_compact_mil"
    input_size: int = 128
    num_channels: int = 1
    num_classes: int = 2
    width_mult: float = 1.0
    cdc_theta: float = 0.6
    mixstyle_p: float = 0.5
    mixstyle_alpha: float = 0.1
    mil_fusion_weight: float = 0.5
    mil_max_weight: float = 0.6
    dropout: float = 0.3
    local_mil_decoupled: bool = False

    # Optimization
    epochs: int = 25
    warmup_epochs: int = 2
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-3
    ema_decay: float = 0.996

    # Losses (clean 2-term objective)
    lambda_cls: float = 1.0
    lambda_mil: float = 0.5
    label_smoothing: float = 0.02
    bce_smoothing: float = 0.05
    spoof_class_weight: float = 1.2

    # Calibration & deploy
    temperature: float = 1.0
    decision_threshold: float = 0.5
    use_clahe: bool = False

    # Core data augmentations
    p_ir_illum: float = 0.70
    p_geom_aug: float = 0.50
    p_surf_border_mask: float = 0.30
    p_cutout_synth: float = 0.25
    p_real_self_blend: float = 0.0
    p_lowres_aug: float = 0.0

    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IRNextConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "IRNextConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
