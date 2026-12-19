"""AutoAMQ Core — Mixed-precision AutoML quantization engine for text LLMs."""

from __future__ import annotations

from autoamq_core.ir import (
    PRESET_CATALOG,
    ConstraintRule,
    ModelMetadata,
    ParetoPoint,
    Provenance,
    QuantPlan,
    QuantSpec,
    QuantTarget,
    ServingConfig,
    SurrogatePredictorData,
    VRAMBreakdown,
    get_preset_specs,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "PRESET_CATALOG",
    "ConstraintRule",
    "ModelMetadata",
    "ParetoPoint",
    "Provenance",
    "QuantPlan",
    "QuantSpec",
    "QuantTarget",
    "ServingConfig",
    "SurrogatePredictorData",
    "VRAMBreakdown",
    "get_preset_specs",
]
