"""ir_fas_next: Minimal pure-CNN single-branch IR classifier for conv block study."""

from ir_fas_next.config import IRNextConfig
from ir_fas_next.model import IRSimpleNet, build_ir_next_model, summarize_edge_budget

__all__ = [
    "IRNextConfig",
    "IRSimpleNet",
    "build_ir_next_model",
    "summarize_edge_budget",
]
