"""Model graph introspection, architecture classification, and structure inference."""

from autoamq.graph.detector import classify_target_role, detect_arch_family, extract_layer_idx
from autoamq.graph.introspector import (
    ModelGraphIntrospector,
    discover_safetensors_shards,
    read_safetensors_shapes,
    remap_constraints_to_runtime_meta,
)
from autoamq.graph.structure import ModelStructureInfo, SSMLayerDims, infer_model_structure

__all__ = [
    "ModelGraphIntrospector",
    "ModelStructureInfo",
    "SSMLayerDims",
    "classify_target_role",
    "detect_arch_family",
    "discover_safetensors_shards",
    "extract_layer_idx",
    "infer_model_structure",
    "read_safetensors_shapes",
    "remap_constraints_to_runtime_meta",
]
