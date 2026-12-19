"""Export result and validation issue models for `CompressedTensorsExporter`."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

IssueSeverity = Literal["error", "warning", "info"]


class ValidationIssue(BaseModel):
    """Structured compatibility check finding."""

    severity: IssueSeverity
    code: str
    message: str
    targets: list[str] = Field(default_factory=list)
    suggestion: str | None = None


class ExportResult(BaseModel):
    """Summary returned by `CompressedTensorsExporter.export`."""

    backend: str = "compressed-tensors"
    track: Literal["track_a", "track_b"] = "track_a"
    output_dir: str | None = None
    config_dict: dict[str, Any] = Field(default_factory=dict)
    issues: list[ValidationIssue] = Field(default_factory=list)
    files_written: list[str] = Field(default_factory=list)
