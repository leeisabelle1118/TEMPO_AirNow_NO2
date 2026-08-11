from __future__ import annotations

from .gnn_mamba import build_gnn_mamba
from .gnn_transformer import build_gnn_transformer

SUPPORTED_MODEL_FAMILIES = ("gnn_transformer", "gnn_mamba")


def build_model(model_family: str):
    family = model_family.strip().lower()
    if family == "gnn_transformer":
        return build_gnn_transformer()
    if family == "gnn_mamba":
        return build_gnn_mamba()
    raise ValueError(
        f"Unsupported model_family '{model_family}'. "
        f"Supported: {SUPPORTED_MODEL_FAMILIES}"
    )
