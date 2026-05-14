from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class VideoJobResult:
    video_id: str
    raw_mp4_path: Path
    requested_seconds: int
    model: str
    size: str


@runtime_checkable
class VideoGenerationProvider(Protocol):
    """Pluggable async video generation (e.g. Sora)."""

    def generate(
        self,
        *,
        prompt: str,
        reference_image: Path | None,
        output_raw_path: Path,
    ) -> VideoJobResult:
        ...
