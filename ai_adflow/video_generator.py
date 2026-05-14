from __future__ import annotations

from pathlib import Path

from ai_adflow.config import Settings, get_settings
from ai_adflow.logging_utils import get_logger
from ai_adflow.providers.openai_sora import OpenAISoraVideoProvider
from ai_adflow.providers.video_base import VideoGenerationProvider, VideoJobResult

log = get_logger(__name__)


def generate_raw_video(
    *,
    prompt: str,
    poster_a_path: Path | None,
    product_image_path: Path | None,
    output_raw_path: Path,
    settings: Settings | None = None,
    provider: VideoGenerationProvider | None = None,
) -> VideoJobResult:
    settings = settings or get_settings()
    provider = provider or OpenAISoraVideoProvider(settings=settings)
    # Keep product identity consistent: use the user-uploaded image as the Sora input_reference first, then poster_a.
    ref: Path | None = None
    if product_image_path and product_image_path.is_file():
        ref = product_image_path
    elif poster_a_path and poster_a_path.is_file():
        ref = poster_a_path
    log.info("video_generator: reference=%s (product_image first)", ref)
    return provider.generate(prompt=prompt, reference_image=ref, output_raw_path=output_raw_path)
