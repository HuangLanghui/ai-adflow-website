from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

try:
    from moviepy.editor import VideoFileClip
except Exception:  # pragma: no cover
    from moviepy import VideoFileClip  # type: ignore[no-redef]

from PIL import Image


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def probe_video_duration_seconds(path: Path) -> float | None:
    """Read MP4 duration in seconds; return None on failure."""
    if not path.is_file():
        return None
    clip = VideoFileClip(str(path))
    try:
        return float(clip.duration)
    except Exception:
        return None
    finally:
        try:
            clip.close()
        except Exception:
            pass


def extract_video_keyframe(video_path: Path, out_png: Path, t: float = 1.0) -> Path:
    clip = VideoFileClip(str(video_path))
    try:
        dur = float(clip.duration)
        tt = min(max(0.05, t), max(0.05, dur - 0.05))
        frame = clip.get_frame(tt)
    finally:
        clip.close()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out_png, format="PNG")
    return out_png


def subclip_compat(clip: Any, start: float, end: float) -> Any:
    fn = getattr(clip, "subclipped", None) or getattr(clip, "subclip")
    return fn(start, end)


ProgressCb = Callable[[str], None] | None
