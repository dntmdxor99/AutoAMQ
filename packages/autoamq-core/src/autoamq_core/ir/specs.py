"""Canonical quantization format specifications (`QuantSpec`) for AutoAMQ v1.0."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

WeightDType = Literal["int", "fp", "bf16", "fp16"]
ScaleDType = Literal["fp16", "bf16", "fp8_e4m3", "e8m0", "fp32"]
ActDType = Literal["none", "int", "fp"]
ActGranularity = Literal["per_tensor", "per_token", "per_group"]
ClipMethod = Literal["minmax", "mse_grid"]

_SCALE_DTYPE_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8_e4m3": 1.0,
    "e8m0": 1.0,
    "fp32": 4.0,
}


class QuantSpec(BaseModel):
    """Immutable specification of a unified Weight + Activation quantization format."""

    model_config = ConfigDict(frozen=True)

    id: str
    weight_dtype: WeightDType
    weight_bits: int
    weight_group_size: int | None = None
    weight_symmetric: bool = True
    scale_dtype: ScaleDType | None = "fp16"

    act_dtype: ActDType = "none"
    act_bits: int = 16
    act_granularity: ActGranularity = "per_token"
    act_group_size: int | None = None
    clip_method: ClipMethod = "minmax"

    @model_validator(mode="after")
    def _validate_fields(self) -> QuantSpec:
        if self.weight_dtype in ("bf16", "fp16"):
            if self.weight_bits != 16:
                raise ValueError(
                    f"Unquantized spec '{self.id}' with dtype={self.weight_dtype} must have weight_bits=16."
                )
        elif self.weight_bits not in (2, 3, 4, 8):
            raise ValueError(
                f"Quantized spec '{self.id}' has unsupported weight_bits={self.weight_bits}; expected 2, 3, 4, or 8."
            )
        if self.weight_group_size is not None and self.weight_group_size <= 0:
            raise ValueError(f"weight_group_size must be positive, got {self.weight_group_size}.")
        if self.act_dtype != "none" and self.act_bits not in (4, 8, 16):
            raise ValueError(f"Unsupported act_bits={self.act_bits} for spec '{self.id}'.")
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
    def scale_bytes(self) -> float:
        """Bytes per scale element."""
        if self.is_unquantized or self.scale_dtype is None:
            return 0.0
        return _SCALE_DTYPE_BYTES[self.scale_dtype]

    def compressed_tensors_format(self) -> str:
        """Map this QuantSpec to vLLM's `compressed-tensors` scheme format name."""
        if self.is_unquantized:
            return "unquantized"
        if self.weight_dtype == "fp":
            if self.weight_bits == 8:
                return "float-quantized"
            if self.weight_bits == 4:
                if self.scale_dtype == "e8m0" or self.weight_group_size == 32:
                    return "mxfp4-pack-quantized"
                return "nvfp4-pack-quantized"
            return "float-quantized"
        # Integer weights
        if self.weight_bits <= 4:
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
        """Estimate `(weight_bytes, metadata_bytes)` for a parameter tensor.

        Parameters
        ----------
        num_params:
            Total number of weight elements.
        num_rows:
            Number of output channels/rows (used for per-channel and per-row group counting).
        cols:
            Optional input/last dimension size. When provided for grouped quantization,
            group count is computed per row (`num_rows * ceil(cols / group_size)`),
            accurately reflecting padded tail groups on non-divisible widths.
        """
        if num_params <= 0:
            return 0.0, 0.0
        if self.is_unquantized:
            return num_params * (self.weight_bits / 8.0), 0.0

        weight_bytes = num_params * (self.weight_bits / 8.0)

        if self.weight_group_size is not None:
            if cols is not None and cols > 0:
                num_groups = max(1, num_rows) * math.ceil(cols / self.weight_group_size)
            else:
                num_groups = math.ceil(num_params / self.weight_group_size)
        else:
            num_groups = max(1, num_rows)

        asym_zp_bytes = (self.weight_bits / 8.0) if not self.weight_symmetric else 0.0
        metadata_bytes = num_groups * (self.scale_bytes + asym_zp_bytes)

        # NVFP4 keeps an additional per-tensor FP32 global scale alongside per-16 FP8 scales.
        if self.compressed_tensors_format() == "nvfp4-pack-quantized":
            metadata_bytes += 4.0

        return weight_bytes, metadata_bytes


PRESET_CATALOG: dict[str, QuantSpec] = {
    "w2a16_int_g64": QuantSpec(
        id="w2a16_int_g64",
        weight_dtype="int",
        weight_bits=2,
        weight_group_size=64,
        weight_symmetric=False,
        scale_dtype="fp16",
        act_dtype="none",
        act_bits=16,
    ),
    "w3a16_int_g128": QuantSpec(
        id="w3a16_int_g128",
        weight_dtype="int",
        weight_bits=3,
        weight_group_size=128,
        weight_symmetric=False,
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
    "w8a8_int8": QuantSpec(
        id="w8a8_int8",
        weight_dtype="int",
        weight_bits=8,
        weight_group_size=None,
        weight_symmetric=True,
        scale_dtype="fp16",
        act_dtype="int",
        act_bits=8,
        act_granularity="per_token",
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
    "nvfp4": QuantSpec(
        id="nvfp4",
        weight_dtype="fp",
        weight_bits=4,
        weight_group_size=16,
        weight_symmetric=True,
        scale_dtype="fp8_e4m3",
        act_dtype="fp",
        act_bits=4,
        act_granularity="per_group",
        act_group_size=16,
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
}


def get_preset_specs(ids: list[str] | None = None) -> dict[str, QuantSpec]:
    """Return a subset (or all) of the preset QuantSpec catalog."""
    if ids is None:
        return dict(PRESET_CATALOG)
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
