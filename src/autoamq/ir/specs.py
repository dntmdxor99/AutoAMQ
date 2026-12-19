"""Canonical vLLM-native quantization format specifications (`QuantSpec`) for AutoAMQ v2."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

WeightDType = Literal["int", "fp", "bf16", "fp16"]
ScaleDType = Literal["fp16", "bf16", "fp8_e4m3", "e8m0", "fp32"]
GlobalScaleDType = Literal["fp32"]
ActDType = Literal["none", "int", "fp"]
ActGranularity = Literal["per_tensor", "per_token", "per_group"]
ActDynamic = Literal[True, False, "local"]

_SCALE_DTYPE_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8_e4m3": 1.0,
    "e8m0": 1.0,
    "fp32": 4.0,
}

DEFAULT_SEARCH_SPECS: tuple[str, ...] = ("w4a16_int_g128", "w8a8_fp8", "bf16")
BLACKWELL_OPTIN_SPECS: frozenset[str] = frozenset({"nvfp4", "nvfp4a16"})


class QuantSpec(BaseModel):
    """Immutable specification of a unified Weight + Activation quantization format."""

    model_config = ConfigDict(frozen=True)

    id: str
    weight_dtype: WeightDType
    weight_bits: int
    weight_group_size: int | None = None
    weight_block_structure: tuple[int, int] | None = None
    weight_symmetric: bool = True
    scale_dtype: ScaleDType | None = "fp16"
    global_scale_dtype: GlobalScaleDType | None = None

    act_dtype: ActDType = "none"
    act_bits: int = 16
    act_granularity: ActGranularity = "per_token"
    act_group_size: int | None = None
    act_dynamic: ActDynamic = True

    @model_validator(mode="after")
    def _validate_fields(self) -> QuantSpec:
        if not self.id.strip():
            raise ValueError("QuantSpec.id must be a non-empty string.")

        if self.weight_dtype in ("bf16", "fp16"):
            if self.weight_bits != 16:
                raise ValueError(
                    f"Unquantized spec '{self.id}' with dtype={self.weight_dtype} must have weight_bits=16."
                )
            if self.act_dtype != "none":
                raise ValueError(
                    f"Unquantized spec '{self.id}' cannot enable activation quantization (act_dtype={self.act_dtype})."
                )
            if self.weight_group_size is not None or self.weight_block_structure is not None:
                raise ValueError(
                    f"Unquantized spec '{self.id}' cannot specify weight_group_size or weight_block_structure."
                )
            return self

        if self.scale_dtype is None:
            raise ValueError(
                f"Quantized spec '{self.id}' must specify a non-null scale_dtype."
            )

        if self.weight_dtype == "int":
            if self.weight_bits not in (4, 8):
                raise ValueError(
                    f"vLLM integer quantization supports 4 or 8 bits; spec '{self.id}' has weight_bits={self.weight_bits}."
                )
        elif self.weight_dtype == "fp":
            if self.weight_bits not in (4, 8):
                raise ValueError(
                    f"Floating-point quantization supports 4 or 8 bits; spec '{self.id}' has weight_bits={self.weight_bits}."
                )
            if not self.weight_symmetric:
                raise ValueError(
                    f"Floating-point spec '{self.id}' must be symmetric (weight_symmetric=True)."
                )

        if self.weight_group_size is not None and self.weight_group_size <= 0:
            raise ValueError(f"weight_group_size must be positive, got {self.weight_group_size}.")
        if self.weight_block_structure is not None:
            if self.weight_group_size is not None:
                raise ValueError(
                    f"Spec '{self.id}' cannot set both weight_group_size and weight_block_structure."
                )
            br, bc = self.weight_block_structure
            if br <= 0 or bc <= 0:
                raise ValueError(
                    f"weight_block_structure entries must be positive, got {self.weight_block_structure}."
                )

        if self.act_dtype == "none":
            if self.act_bits != 16:
                raise ValueError(
                    f"Spec '{self.id}' with act_dtype='none' must have act_bits=16, got {self.act_bits}."
                )
        else:
            if self.act_dtype == "int" and self.act_bits != 8:
                raise ValueError(
                    f"Spec '{self.id}' has unsupported integer act_bits={self.act_bits}; expected 8."
                )
            if self.act_dtype == "fp" and self.act_bits not in (4, 8):
                raise ValueError(
                    f"Spec '{self.id}' has unsupported float act_bits={self.act_bits}; expected 4 or 8."
                )
            if self.act_granularity == "per_group" and (
                self.act_group_size is None or self.act_group_size <= 0
            ):
                raise ValueError(
                    f"Spec '{self.id}' uses act_granularity='per_group' and requires positive act_group_size."
                )

        return self

    @property
    def is_unquantized(self) -> bool:
        """Return True if weights are kept in full BF16/FP16 precision."""
        return self.weight_dtype in ("bf16", "fp16") and self.act_dtype == "none"

    @property
    def is_nvfp4(self) -> bool:
        """Return True for NVFP4 / NVFP4A16 (FP4 + FP8 group-16 + FP32 global scale)."""
        return (
            self.weight_dtype == "fp"
            and self.weight_bits == 4
            and (self.scale_dtype == "fp8_e4m3" or self.global_scale_dtype == "fp32")
        )

    @property
    def is_mxfp4(self) -> bool:
        """Return True for MXFP4 / MXFP4A16 (FP4 + E8M0 group-32)."""
        return (
            self.weight_dtype == "fp"
            and self.weight_bits == 4
            and self.scale_dtype == "e8m0"
        )

    @property
    def scale_bytes(self) -> float:
        """Bytes per scale element."""
        if self.is_unquantized or self.scale_dtype is None:
            return 0.0
        return _SCALE_DTYPE_BYTES[self.scale_dtype]

    def compressed_tensors_format(self) -> str:
        """Map this QuantSpec to vLLM's `compressed-tensors` scheme format name."""
        if self.is_unquantized:
            return "dense"
        if self.weight_dtype == "fp":
            if self.weight_bits == 8:
                return "float-quantized"
            if self.weight_bits == 4:
                if self.is_mxfp4:
                    return "mxfp4-pack-quantized"
                return "nvfp4-pack-quantized"
            return "float-quantized"
        # Integer weights (4-bit or 8-bit)
        if self.weight_bits == 4:
            return "pack-quantized"
        if self.weight_bits == 8 and self.act_dtype == "none":
            return "pack-quantized"
        return "int-quantized"

    def estimate_param_bytes(
        self,
        num_params: int,
        num_rows: int = 1,
        cols: int | None = None,
    ) -> tuple[float, float]:
        """Estimate `(weight_bytes, metadata_bytes)` for a parameter tensor."""
        if num_params <= 0:
            return 0.0, 0.0
        if self.is_unquantized:
            return num_params * (self.weight_bits / 8.0), 0.0

        weight_bytes = num_params * (self.weight_bits / 8.0)

        if self.weight_block_structure is not None:
            br, bc = self.weight_block_structure
            eff_cols = cols if (cols is not None and cols > 0) else max(1, num_params // max(1, num_rows))
            num_groups = math.ceil(max(1, num_rows) / br) * math.ceil(eff_cols / bc)
        elif self.weight_group_size is not None:
            if cols is not None and cols > 0:
                num_groups = max(1, num_rows) * math.ceil(cols / self.weight_group_size)
            else:
                num_groups = math.ceil(num_params / self.weight_group_size)
        else:
            num_groups = max(1, num_rows)

        asym_zp_bytes = (self.weight_bits / 8.0) if not self.weight_symmetric else 0.0
        metadata_bytes = num_groups * (self.scale_bytes + asym_zp_bytes)

        if self.global_scale_dtype == "fp32" or self.is_nvfp4:
            metadata_bytes += 4.0

        return weight_bytes, metadata_bytes


PRESET_CATALOG: dict[str, QuantSpec] = {
    # Unquantized
    "bf16": QuantSpec(
        id="bf16",
        weight_dtype="bf16",
        weight_bits=16,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype=None,
        act_dtype="none",
        act_bits=16,
    ),
    "fp16": QuantSpec(
        id="fp16",
        weight_dtype="fp16",
        weight_bits=16,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype=None,
        act_dtype="none",
        act_bits=16,
    ),
    # Integer Weight-Only (vLLM WNA16 supported: 4-bit and 8-bit)
    "w4a16_int_g32": QuantSpec(
        id="w4a16_int_g32",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=32,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    "w4a16_int_g64": QuantSpec(
        id="w4a16_int_g64",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=64,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    "w4a16_int_g128": QuantSpec(
        id="w4a16_int_g128",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    "w4a16_asym_g128": QuantSpec(
        id="w4a16_asym_g128",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=False,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    "w8a16_int_ch": QuantSpec(
        id="w8a16_int_ch",
        weight_dtype="int",
        weight_bits=8,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    # Integer Weight + Activation / Mixed
    "w8a8_int8": QuantSpec(
        id="w8a8_int8",
        weight_dtype="int",
        weight_bits=8,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype="fp32",
        act_dtype="int",
        act_bits=8,
        act_granularity="per_token",
    ),
    "w4a8_fp8": QuantSpec(
        id="w4a8_fp8",
        weight_dtype="int",
        weight_bits=4,
        weight_group_size=128,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="fp",
        act_bits=8,
        act_granularity="per_token",
    ),
    # Floating-Point (FP8 / FP8 Block / MXFP4)
    "w8a16_fp8": QuantSpec(
        id="w8a16_fp8",
        weight_dtype="fp",
        weight_bits=8,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype="fp32",
        act_dtype="none",
        act_bits=16,
    ),
    "w8a8_fp8": QuantSpec(
        id="w8a8_fp8",
        weight_dtype="fp",
        weight_bits=8,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype="fp32",
        act_dtype="fp",
        act_bits=8,
        act_granularity="per_token",
    ),
    "fp8_block": QuantSpec(
        id="fp8_block",
        weight_dtype="fp",
        weight_bits=8,
        weight_group_size=None,
        weight_block_structure=(128, 128),
        weight_symmetric=True,
        scale_dtype="fp32",
        act_dtype="fp",
        act_bits=8,
        act_granularity="per_group",
        act_group_size=128,
    ),
    "mxfp4": QuantSpec(
        id="mxfp4",
        weight_dtype="fp",
        weight_bits=4,
        weight_group_size=32,
        weight_symmetric=True,
        scale_dtype="e8m0",
        act_dtype="fp",
        act_bits=4,
        act_granularity="per_group",
        act_group_size=32,
    ),
    "mxfp4a16": QuantSpec(
        id="mxfp4a16",
        weight_dtype="fp",
        weight_bits=4,
        weight_group_size=32,
        weight_symmetric=True,
        scale_dtype="e8m0",
        act_dtype="none",
        act_bits=16,
    ),
    # Blackwell Opt-In Only (silicon-fixed group_size=16, tensor_group, reciprocal global_scale)
    "nvfp4": QuantSpec(
        id="nvfp4",
        weight_dtype="fp",
        weight_bits=4,
        weight_group_size=16,
        weight_symmetric=True,
        scale_dtype="fp8_e4m3",
        global_scale_dtype="fp32",
        act_dtype="fp",
        act_bits=4,
        act_granularity="per_group",
        act_group_size=16,
        act_dynamic="local",
    ),
    "nvfp4a16": QuantSpec(
        id="nvfp4a16",
        weight_dtype="fp",
        weight_bits=4,
        weight_group_size=16,
        weight_symmetric=True,
        scale_dtype="fp8_e4m3",
        global_scale_dtype="fp32",
        act_dtype="none",
        act_bits=16,
    ),
}


def get_preset_specs(
    ids: list[str] | tuple[str, ...] | None = None,
    *,
    include_blackwell_optin: bool = False,
) -> dict[str, QuantSpec]:
    """Return a subset (or default catalog) of preset `QuantSpec` definitions.

    When `ids` is `None`, returns all standard vLLM presets excluding Blackwell opt-in
    (`nvfp4`, `nvfp4a16`) unless `include_blackwell_optin=True`. Explicit `ids` can
    always select `nvfp4`/`nvfp4a16` directly.
    """
    if ids is None:
        if include_blackwell_optin:
            return dict(PRESET_CATALOG)
        return {
            sid: spec
            for sid, spec in PRESET_CATALOG.items()
            if sid not in BLACKWELL_OPTIN_SPECS
        }
    result: dict[str, QuantSpec] = {}
    for spec_id in ids:
        if spec_id not in PRESET_CATALOG:
            available = ", ".join(sorted(PRESET_CATALOG))
            raise KeyError(f"Unknown preset QuantSpec '{spec_id}'. Available: {available}")
        result[spec_id] = PRESET_CATALOG[spec_id]
    return result


def pick_unquantized_spec_id(catalog: dict[str, QuantSpec], default: str = "bf16") -> str:
    """Return the preferred unquantized spec ID from `catalog` (or `default` fallback)."""
    for preferred in ("bf16", "fp16"):
        if preferred in catalog:
            return preferred
    for spec_id, spec in catalog.items():
        if spec.is_unquantized:
            return spec_id
    return default
