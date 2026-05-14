from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from dotenv import load_dotenv

from ai_adflow.exceptions import ConfigurationError

load_dotenv()


def _truthy(val: str | None) -> bool:
    if val is None:
        return False
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get(key: str, default: str | None = None) -> str | None:
    v = os.getenv(key)
    if v is None or v.strip() == "":
        return default
    return v


def _require(key: str) -> str:
    v = _get(key)
    if not v:
        raise ConfigurationError(f"Missing required environment variable: {key}")
    return v


def _int(key: str, default: int) -> int:
    raw = _get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ConfigurationError(f"Invalid integer for {key}: {raw}") from e


def _float(key: str, default: float) -> float:
    raw = _get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ConfigurationError(f"Invalid float for {key}: {raw}") from e


def _csv_ints(key: str, default: Sequence[int]) -> list[int]:
    raw = _get(key)
    if not raw:
        return list(default)
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out or list(default)


def _parse_wxh(key: str) -> tuple[int, int]:
    raw = _require(key)
    try:
        w, h = raw.lower().split("x")
        return int(w), int(h)
    except Exception as e:
        raise ConfigurationError(f"Invalid WxH for {key}: {raw}") from e


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    cost_saver_mode: bool

    openai_text_model: str
    openai_vision_model: str
    openai_vision_fallback_model: str
    openai_image_model: str
    openai_video_model: str
    openai_tts_model: str

    openai_image_size: str
    openai_image_size_fallbacks: list[str]
    openai_image_quality: str
    openai_image_n: int

    video_size: str
    video_seconds_requested: int
    video_seconds_fallbacks: list[int]
    video_trim_output_seconds: float
    video_max_output_seconds: float
    video_voiceover_tail_pad_seconds: float
    video_poll_interval_sec: float
    enable_portrait_video_exports: bool
    video_export_fps: int

    enable_tts: bool
    enable_bgm: bool
    enable_video_generation: bool
    bgm_audio_path: str | None
    tts_voice: str
    tts_chars_per_second: float

    prompt_max_chars: int | None
    max_output_tokens_analyzer: int
    max_output_tokens_copywriter: int
    max_output_tokens_quality: int

    log_level: str
    openai_timeout_sec: float

    export_poster_9_16: bool
    export_poster_1_1: bool
    export_banner_16_9: bool

    quality_check_video: bool
    quality_check_poster_b: bool
    quality_check_lifestyle: bool

    assembler_font_path: str | None
    assembler_margin_px: int
    assembler_skip_text_overlay: bool

    export_size_poster_9_16: tuple[int, int]
    export_size_poster_1_1: tuple[int, int]
    export_size_banner_16_9: tuple[int, int]
    bgm_volume: float

    @property
    def video_seconds_candidates(self) -> list[int]:
        seen: set[int] = set()
        ordered: list[int] = []
        for s in [self.video_seconds_requested, *self.video_seconds_fallbacks]:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        return ordered


@lru_cache
def get_settings() -> Settings:
    api_key = _require("OPENAI_API_KEY")
    cost_saver = _truthy(_get("COST_SAVER_MODE", "false"))

    text_model = _require("OPENAI_TEXT_MODEL")
    vision_model = _require("OPENAI_VISION_MODEL")
    vision_fb = _require("OPENAI_VISION_FALLBACK_MODEL")
    image_model = _require("OPENAI_IMAGE_MODEL")
    video_model = _require("OPENAI_VIDEO_MODEL")
    tts_model = _require("OPENAI_TTS_MODEL")

    image_size = _require("OPENAI_IMAGE_SIZE")
    fallbacks_raw = _get("OPENAI_IMAGE_SIZE_FALLBACKS", "")
    image_fallbacks = [x.strip() for x in fallbacks_raw.split(",") if x.strip()]

    image_quality = _require("OPENAI_IMAGE_QUALITY")
    image_n = _int("OPENAI_IMAGE_N", 1)
    if image_n < 1:
        raise ConfigurationError("OPENAI_IMAGE_N must be >= 1")

    video_size = _require("OPENAI_VIDEO_SIZE")
    video_seconds = _int("OPENAI_VIDEO_SECONDS", 8)
    video_fb = _csv_ints("OPENAI_VIDEO_SECONDS_FALLBACKS", [])
    trim_out = _float("OPENAI_VIDEO_TRIM_OUTPUT_SECONDS", 12.0)
    video_max_out = _float("VIDEO_MAX_OUTPUT_SECONDS", 12.0)
    vo_tail_pad = _float("VIDEO_VOICEOVER_TAIL_PAD_SEC", 0.35)
    tts_cps = _float("TTS_CHARS_PER_SECOND", 14.0)
    poll = _float("OPENAI_VIDEO_POLL_INTERVAL_SEC", 10.0)
    video_export_fps = _int("VIDEO_EXPORT_FPS", 24)

    enable_tts = _truthy(_get("ENABLE_TTS", "false"))
    enable_bgm = _truthy(_get("ENABLE_BGM", "false"))
    ev_raw = _get("ENABLE_VIDEO_GENERATION")
    ev_defined = ev_raw is not None and str(ev_raw).strip() != ""
    if cost_saver:
        # In cost-saver testing, Sora is not called by default. To run a short video test, set ENABLE_VIDEO_GENERATION=true.
        enable_video = _truthy(ev_raw) if ev_defined else False
    else:
        enable_video = _truthy(ev_raw) if ev_defined else True
    bgm_path = _get("BGM_AUDIO_PATH")
    tts_voice = _require("TTS_VOICE")

    prompt_raw = _get("PROMPT_MAX_CHARS")
    pmc = int(prompt_raw) if prompt_raw else None
    if cost_saver and pmc is None:
        raise ConfigurationError(
            "When COST_SAVER_MODE=true you must set PROMPT_MAX_CHARS (e.g. 300) in .env."
        )

    max_an = _int("OPENAI_MAX_OUTPUT_TOKENS_ANALYZER", 4096)
    max_cp = _int("OPENAI_MAX_OUTPUT_TOKENS_COPYWRITER", 4096)
    max_q = _int("OPENAI_MAX_OUTPUT_TOKENS_QUALITY", 4096)

    log_level = _get("LOG_LEVEL", "INFO") or "INFO"
    timeout = _float("OPENAI_TIMEOUT_SEC", 600.0)

    export_916 = _truthy(_get("EXPORT_POSTER_9_16", "true"))
    export_11 = _truthy(_get("EXPORT_POSTER_1_1", "true"))
    export_banner = _truthy(_get("EXPORT_BANNER_16_9", "true"))

    qc_video = _truthy(_get("QUALITY_CHECK_VIDEO", "true"))
    qc_pb = _truthy(_get("QUALITY_CHECK_POSTER_B", "true"))
    qc_ls = _truthy(_get("QUALITY_CHECK_LIFESTYLE", "true"))

    font_path = _get("ASSEMBLER_FONT_PATH")
    margin = _int("ASSEMBLER_MARGIN_PX", 48)
    skip_text_overlay = _truthy(_get("ASSEMBLER_SKIP_TEXT_OVERLAY", "false"))
    portrait_exports = _truthy(_get("ENABLE_PORTRAIT_VIDEO_EXPORTS", "true"))

    sz_916 = _parse_wxh("EXPORT_SIZE_POSTER_9_16")
    sz_11 = _parse_wxh("EXPORT_SIZE_POSTER_1_1")
    sz_b16 = _parse_wxh("EXPORT_SIZE_BANNER_16_9")
    bgm_volume = _float("BGM_VOLUME", 0.12)

    if cost_saver:
        enable_tts = False
        enable_bgm = False
        portrait_exports = False
        export_916 = False
        export_11 = False
        export_banner = False
        qc_video = False
        qc_pb = False
        qc_ls = False
        image_n = 1

    return Settings(
        openai_api_key=api_key,
        cost_saver_mode=cost_saver,
        openai_text_model=text_model,
        openai_vision_model=vision_model,
        openai_vision_fallback_model=vision_fb,
        openai_image_model=image_model,
        openai_video_model=video_model,
        openai_tts_model=tts_model,
        openai_image_size=image_size,
        openai_image_size_fallbacks=image_fallbacks,
        openai_image_quality=image_quality,
        openai_image_n=image_n,
        video_size=video_size,
        video_seconds_requested=video_seconds,
        video_seconds_fallbacks=video_fb,
        video_trim_output_seconds=trim_out,
        video_max_output_seconds=video_max_out,
        video_voiceover_tail_pad_seconds=vo_tail_pad,
        video_poll_interval_sec=poll,
        enable_portrait_video_exports=portrait_exports,
        video_export_fps=video_export_fps,
        enable_tts=enable_tts,
        enable_bgm=enable_bgm,
        enable_video_generation=enable_video,
        bgm_audio_path=bgm_path,
        tts_voice=tts_voice,
        tts_chars_per_second=tts_cps,
        prompt_max_chars=pmc,
        max_output_tokens_analyzer=max_an,
        max_output_tokens_copywriter=max_cp,
        max_output_tokens_quality=max_q,
        log_level=log_level,
        openai_timeout_sec=timeout,
        export_poster_9_16=export_916,
        export_poster_1_1=export_11,
        export_banner_16_9=export_banner,
        quality_check_video=qc_video,
        quality_check_poster_b=qc_pb,
        quality_check_lifestyle=qc_ls,
        assembler_font_path=font_path,
        assembler_margin_px=margin,
        assembler_skip_text_overlay=skip_text_overlay,
        export_size_poster_9_16=sz_916,
        export_size_poster_1_1=sz_11,
        export_size_banner_16_9=sz_b16,
        bgm_volume=bgm_volume,
    )


def clear_settings_cache() -> None:
    get_settings.cache_clear()
