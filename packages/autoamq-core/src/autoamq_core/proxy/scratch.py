"""Single reusable scratch buffer for O(largest single layer) RTN fake-quant overhead."""

from __future__ import annotations

import math

import torch


class SingleScratchBuffer:
    """Allocates a single reusable tensor buffer sized to the largest parameter seen.

    Guarantees O(largest single layer) extra VRAM/RAM overhead during On-the-Fly RTN
    evaluation and zero duplicate full-model weight copies.
    """

    def __init__(self) -> None:
        self._buffer: torch.Tensor | None = None
        self._max_numel: int = 0
        self._allocations: int = 0
        self._reuses: int = 0

    @property
    def max_numel(self) -> int:
        """Maximum element count requested so far."""
        return self._max_numel

    @property
    def allocations(self) -> int:
        """Total number of underlying buffer allocations performed."""
        return self._allocations

    @property
    def reuses(self) -> int:
        """Total number of calls that reused the existing allocation."""
        return self._reuses

    @property
    def allocated_bytes(self) -> int:
        """Current underlying buffer size in bytes."""
        if self._buffer is None:
            return 0
        return int(self._buffer.numel() * self._buffer.element_size())

    def get_buffer(
        self,
        shape: tuple[int, ...] | torch.Size,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Return a view of `shape`, `dtype`, `device` backed by the single scratch allocation."""
        numel = math.prod(shape) if len(shape) > 0 else 1
        dev = torch.device(device)

        if numel == 0:
            return torch.empty(shape, dtype=dtype, device=dev)

        elem_size = torch.empty((), dtype=dtype).element_size()
        needed_bytes = numel * elem_size

        if (
            self._buffer is None
            or self._buffer.device != dev
            or self._buffer.numel() < needed_bytes
        ):
            self._buffer = torch.empty(needed_bytes, dtype=torch.uint8, device=dev)
            self._allocations += 1
        else:
            self._reuses += 1

        if numel > self._max_numel:
            self._max_numel = numel

        return self._buffer[:needed_bytes].view(dtype).view(shape)

    def clear(self) -> None:
        """Release the underlying buffer."""
        self._buffer = None
        self._max_numel = 0
