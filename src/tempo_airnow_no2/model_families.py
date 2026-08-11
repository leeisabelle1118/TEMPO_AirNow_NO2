# Backward-compatible re-export — implementation lives in models/
from .models import SUPPORTED_MODEL_FAMILIES, build_model

__all__ = ["SUPPORTED_MODEL_FAMILIES", "build_model"]
