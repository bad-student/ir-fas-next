"""ir_fas_next: Clean, edge-lightweight pure-CNN IR Face Anti-Spoofing (IRCompactMILNet)."""

from ir_fas_next.config import IRNextConfig
from ir_fas_next.model import IRCompactMILNet, build_ir_next_model, summarize_edge_budget

__all__ = [
    "IRNextConfig",
    "IRCompactMILNet",
    "build_ir_next_model",
    "summarize_edge_budget",
]
