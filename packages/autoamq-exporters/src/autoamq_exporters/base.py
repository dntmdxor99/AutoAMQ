"""Abstract base classes, validation schemas, and exporter registry for AutoAMQ."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from autoamq_core.ir import QuantPlan

ValidationSeverity = Literal["error", "warning", "info"]


class ValidationIssue(BaseModel):
    """Single compatibility or alignment issue reported by an exporter validator."""

    severity: ValidationSeverity
    code: str
    message: str
    targets: list[str] = Field(default_factory=list)
    suggestion: str | None = None


class ExportResult(BaseModel):
    """Result metadata produced by an exporter checkpoint packing or recipe export."""

    backend: str
    output_dir: str | None = None
    config_dict: dict[str, Any]
    issues: list[ValidationIssue] = Field(default_factory=list)
    files_written: list[str] = Field(default_factory=list)


class BaseExporter(ABC):
    """Abstract interface for backend quantization exporters."""

    name: str

    @abstractmethod
    def validate(self, plan: QuantPlan, solution_id: str | None = None) -> list[ValidationIssue]:
        """Validate QuantPlan compatibility against target backend constraints."""

    @abstractmethod
    def export_config(self, plan: QuantPlan, solution_id: str | None = None) -> dict[str, Any]:
        """Build the target backend quantization configuration dictionary."""

    @abstractmethod
    def pack_checkpoint(
        self,
        plan: QuantPlan,
        model_path: str | Path,
        output_dir: str | Path,
        solution_id: str | None = None,
        **kwargs: Any,
    ) -> ExportResult:
        """Quantize/pack weights or emit backend recipes into `output_dir`."""


_EXPORTER_REGISTRY: dict[str, type[BaseExporter]] = {}


def register_exporter(name: str, cls: type[BaseExporter]) -> None:
    """Register an exporter class under `name`."""
    if not isinstance(cls, type) or not issubclass(cls, BaseExporter):
        raise TypeError(f"Exporter '{name}' must be a subclass of BaseExporter, got {cls!r}.")
    _EXPORTER_REGISTRY[name] = cls


def get_exporter(name: str, **kwargs: Any) -> BaseExporter:
    """Instantiate a registered exporter by name."""
    if name not in _EXPORTER_REGISTRY:
        available = ", ".join(sorted(_EXPORTER_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown exporter '{name}'. Available exporters: {available}")
    return _EXPORTER_REGISTRY[name](**kwargs)


def list_exporters() -> list[str]:
    """Return sorted names of all registered exporters."""
    return sorted(_EXPORTER_REGISTRY)
