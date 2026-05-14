from __future__ import annotations

from pathlib import Path

from openai import OpenAI

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import OpenAIAPIError
from ai_adflow.logging_utils import get_logger

log = get_logger(__name__)


def synthesize_voiceover(
    text: str,
    *,
    output_path: Path,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> Path:
    settings = settings or get_settings()
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = client.audio.speech.create(
            model=settings.openai_tts_model,
            voice=settings.tts_voice,
            input=text[:4000],
        )
        resp.stream_to_file(str(output_path))
    except Exception as e:
        raise OpenAIAPIError(f"TTS speech.create failed: {e}") from e

    log.info("audio_generator: wrote %s", output_path)
    return output_path
