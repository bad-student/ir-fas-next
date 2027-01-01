"""Minimal configuration for single-branch IR-FAS convolution experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class IRNextConfig:
    # Architecture
    arch: str = "ir_simple"
    input_size: int = 128
    num_channels: int = 1
    num_classes: int = 2
    width_mult: float = 1.0
    cdc_theta: float = 0.6
    dropout: float = 0.2

    # Optimization
    epochs: int = 20
    warmup_epochs: int = 2
    batch_size: int = 256
    lr: float = 8e-4
    weight_decay: float = 2e-3
    label_smoothing: float = 0.0

    # Basic augmentation & deploy
    p_geom_aug: float = 0.5
    decision_threshold: float = 0.5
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
