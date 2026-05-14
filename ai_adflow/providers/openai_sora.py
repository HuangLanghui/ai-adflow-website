from __future__ import annotations

import time
from pathlib import Path

from openai import OpenAI
from PIL import Image

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import VideoGenerationError
from ai_adflow.logging_utils import get_logger
from ai_adflow.providers.video_base import VideoGenerationProvider, VideoJobResult

log = get_logger(__name__)


def _parse_size(size: str) -> tuple[int, int]:
    try:
        w, h = size.lower().split("x")
        return int(w), int(h)
    except Exception as e:
        raise VideoGenerationError(f"Invalid OPENAI_VIDEO_SIZE: {size}") from e


def _resize_reference(src: Path, target_size: str, work_dir: Path) -> Path:
    tw, th = _parse_size(target_size)
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / f"video_ref_{tw}x{th}.png"
    with Image.open(src) as im:
        im = im.convert("RGBA")
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        im.save(out, format="PNG")
    return out


def _reference_target_size(reference: Path | None, settings: Settings) -> str:
    """
    Consistent with creative images: preferably use the actual pixel size of the reference image, usually poster_a, as the video_ref WxH.
    If it cannot be read, fall back to OPENAI_IMAGE_SIZE (non-auto), then OPENAI_VIDEO_SIZE.
    """
    if reference and reference.is_file():
        try:
            with Image.open(reference) as im:
                w, h = im.size
            if w > 0 and h > 0:
                return f"{w}x{h}"
        except Exception as e:
            log.warning("video_ref: could not read reference dimensions: %s", e)
    img_sz = (settings.openai_image_size or "").strip()
    if img_sz and img_sz.lower() != "auto":
        return img_sz
    return settings.video_size


class OpenAISoraVideoProvider(VideoGenerationProvider):
    """OpenAI Sora Videos API with polling and MP4 download."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or OpenAI(
            api_key=self.settings.openai_api_key,
            timeout=self.settings.openai_timeout_sec,
        )
        if not hasattr(self.client, "videos"):
            raise VideoGenerationError(
                "The installed openai package does not expose client.videos; "
                "upgrade with: pip install -U openai"
            )

    def generate(
        self,
        *,
        prompt: str,
        reference_image: Path | None,
        output_raw_path: Path,
    ) -> VideoJobResult:
        output_raw_path.parent.mkdir(parents=True, exist_ok=True)
        work = output_raw_path.parent / "video_work"
        ref_path: Path | None = None
        if reference_image and reference_image.is_file():
            try:
                ref_target = _reference_target_size(reference_image, self.settings)
                ref_path = _resize_reference(reference_image, ref_target, work)
                log.info(
                    "video_ref %s (WxH %s, same as creative stills for Sora input_reference)",
                    ref_path.name,
                    ref_target,
                )
            except Exception as e:
                log.warning("Reference resize failed, continuing without image: %s", e)
                ref_path = None

        last_exc: Exception | None = None
        used_seconds = self.settings.video_seconds_requested
        video_id = ""

        phases: list[tuple[str, Path | None]] = []
        if ref_path is not None:
            phases.append(("with_reference", ref_path))
        phases.append(("no_reference", None))

        created = False
        for phase_name, rp in phases:
            for sec in self.settings.video_seconds_candidates:
                kwargs: dict = {
                    "model": self.settings.openai_video_model,
                    "prompt": prompt,
                    "size": self.settings.video_size,
                    "seconds": sec,
                }
                try:
                    if rp is not None:
                        with rp.open("rb") as fh:
                            kwargs["input_reference"] = fh
                            job = self.client.videos.create(**kwargs)
                    else:
                        job = self.client.videos.create(**kwargs)
                except Exception as e:
                    last_exc = e
                    log.warning(
                        "videos.create failed phase=%s seconds=%s: %s",
                        phase_name,
                        sec,
                        e,
                    )
                    continue
                video_id = getattr(job, "id", None) or str(job)
                used_seconds = sec
                log.info(
                    "Sora job created id=%s seconds=%s phase=%s",
                    video_id,
                    sec,
                    phase_name,
                )
                created = True
                break
            if created:
                break

        if not created:
            raise VideoGenerationError(
                "Unable to start video job with any seconds/reference fallback.",
                details={"last_error": str(last_exc)},
            ) from last_exc

        while True:
            status_obj = self.client.videos.retrieve(video_id)
            status = getattr(status_obj, "status", None)
            if status is None and isinstance(status_obj, dict):
                status = status_obj.get("status")
            progress = getattr(status_obj, "progress", None)
            log.info("Sora status=%s progress=%s", status, progress)
            st = str(status).lower() if status is not None else ""
            if st in {"completed", "succeeded", "success"}:
                break
            if st == "failed":
                err = getattr(status_obj, "error", None)
                msg = getattr(err, "message", str(err)) if err else "unknown"
                raise VideoGenerationError(f"Sora job failed: {msg}")
            time.sleep(self.settings.video_poll_interval_sec)

        try:
            content = self.client.videos.download_content(video_id, variant="video")
        except TypeError:
            content = self.client.videos.download_content(video_id)

        if hasattr(content, "write_to_file"):
            content.write_to_file(str(output_raw_path))
        elif hasattr(content, "read"):
            output_raw_path.write_bytes(content.read())
        else:
            raise VideoGenerationError(
                "Unexpected download_content payload; upgrade openai or inspect SDK return type."
            )

        log.info("Downloaded raw video to %s", output_raw_path)
        return VideoJobResult(
            video_id=video_id,
            raw_mp4_path=output_raw_path,
            requested_seconds=int(used_seconds),
            model=self.settings.openai_video_model,
            size=self.settings.video_size,
        )
