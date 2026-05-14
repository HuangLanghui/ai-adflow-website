from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from ai_adflow import audio_generator, copywriter, image_generator, product_analyzer, quality_checker
from ai_adflow.assembler import assemble_outputs
from ai_adflow.config import Settings, clear_settings_cache, get_settings
from ai_adflow.exceptions import AdFlowError
from ai_adflow.logging_utils import get_logger, setup_logging
from ai_adflow.utils_io import extract_video_keyframe, probe_video_duration_seconds, save_json
from ai_adflow.schemas import GenerationPlan
from ai_adflow.video_generator import generate_raw_video

log = get_logger(__name__)


def tts_narration_from_plan(plan: GenerationPlan) -> str:
    """
    The only copy source for final-video TTS is `copies.professional.body` in `02_generation_plan.json`
   It uses the same source as the main poster copy and takes only the first sentence, avoiding mismatch caused by mixing it with `voiceover_script`.
    """
    raw = (plan.copies.professional.body or "").strip()
    if not raw:
        return ""
    chunks = re.split(r"(?<=[.!?。！？])\s+", raw)
    first = (chunks[0] if chunks else raw).strip()
    max_chars = 280
    if len(first) > max_chars:
        cut = first[:max_chars]
        sp = cut.rfind(" ")
        first = (cut[:sp] if sp > max_chars // 2 else cut).rstrip(",;:") + "…"
    return first


def narration_fit_to_max_seconds(
    text: str,
    max_seconds: float,
    *,
    chars_per_second: float,
) -> str:
    """
    For a fixed final duration, estimate readable characters using a conservative English speaking rate and truncate at word boundaries to prevent the voiceover from exceeding the video.
    Speech rate can be adjusted with the TTS_CHARS_PER_SECOND environment variable; default is 14.
    """
    if not text or max_seconds <= 0.15:
        return ""
    t = " ".join(text.split())
    budget = max(6, int(max_seconds * chars_per_second))
    if len(t) <= budget:
        return t
    cut = t[:budget]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    out = cut.rstrip(",;:")
    return (out + "…") if out else (t[: max(6, budget // 2)] + "…")


ProgressCb = Callable[[str], None] | None


def run_adflow(
    *,
    product_image_path: Path | None,
    product_name: str,
    brand_name: str | None,
    logo_path: Path | None,
    output_dir: Path,
    settings: Settings | None = None,
    client: OpenAI | None = None,
    progress: ProgressCb = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )

    def p(msg: str) -> None:
        log.info(msg)
        if progress:
            progress(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    inter = output_dir / "intermediate"
    inter.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    p("step:product_analyzer")
    try:
        profile = product_analyzer.analyze_product(
            product_name=product_name,
            brand_name=brand_name,
            product_image_path=product_image_path,
            settings=settings,
            client=client,
        )
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"Product analysis failed: {e}") from e
    save_json(inter / "01_product_profile.json", profile.to_dict())
    save_json(output_dir / "product_profile.json", profile.to_dict())

    p("step:copywriter")
    try:
        plan = copywriter.build_generation_plan(profile, settings=settings, client=client)
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"Copywriting failed: {e}") from e

    tts_narration_text = tts_narration_from_plan(plan)
    plan_export: dict[str, Any] = {
        "copies": plan.copies.to_dict(),
        "image_prompts": plan.image_prompts.to_dict(),
        "voiceover_script": plan.voiceover_script,
        "tts_narration_text": tts_narration_text,
        "tts_narration_source": (
            "copies.professional.body (first sentence); TTS uses tts_narration_for_video after length fit to video"
        ),
    }
    save_json(
        inter / "02_generation_plan.json",
        {**plan_export, "raw": plan.raw},
    )
    save_json(output_dir / "generation_plan.json", plan_export)

    p("step:image_generator")
    try:
        image_paths = image_generator.generate_creative_images(
            plan.image_prompts,
            product_image_path=product_image_path,
            output_dir=output_dir,
            settings=settings,
            client=client,
            progress=progress,
        )
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"Image generation failed: {e}") from e
    save_json(inter / "03_image_paths.json", {k: str(v) for k, v in image_paths.items()})

    raw_video_path: Path | None = None
    vjob_meta: dict[str, Any] = {}
    if settings.enable_video_generation:
        p("step:video_generator")
        out_raw = output_dir / "raw_video.mp4"
        try:
            vjob = generate_raw_video(
                prompt=plan.image_prompts.video,
                poster_a_path=image_paths.get("poster_a"),
                product_image_path=product_image_path,
                output_raw_path=out_raw,
                settings=settings,
            )
            raw_video_path = out_raw
            vjob_meta = {
                "video_id": vjob.video_id,
                "requested_seconds": vjob.requested_seconds,
                "model": vjob.model,
                "size": vjob.size,
                "raw_path": str(vjob.raw_mp4_path),
            }
        except AdFlowError:
            raise
        except Exception as e:
            raise AdFlowError(f"Video generation failed: {e}") from e
    else:
        log.info("Video generation disabled (ENABLE_VIDEO_GENERATION / cost-saver defaults); skipping Sora.")
        vjob_meta = {
            "skipped": True,
            "reason": "enable_video_generation is false in settings",
        }
    save_json(inter / "04_video_job.json", vjob_meta)

    voice_path: Path | None = None
    p("step:audio_generator")
    try:
        if settings.enable_tts:
            base = tts_narration_text
            if not base:
                log.warning(
                    "TTS skipped: copies.professional.body is empty in the plan JSON; "
                    "narration is not taken from voiceover_script (by design)."
                )
            else:
                cap = float(settings.video_max_output_seconds)
                trim = float(settings.video_trim_output_seconds)
                tail_pad = float(settings.video_voiceover_tail_pad_seconds)
                cps = float(settings.tts_chars_per_second)
                raw_sec = (
                    probe_video_duration_seconds(raw_video_path)
                    if raw_video_path and raw_video_path.is_file()
                    else None
                )
                if raw_sec is not None:
                    timeline = min(cap, trim, raw_sec)
                else:
                    rs = vjob_meta.get("requested_seconds")
                    if rs is not None:
                        try:
                            timeline = min(cap, trim, float(rs))
                        except (TypeError, ValueError):
                            timeline = min(cap, trim)
                    else:
                        timeline = min(cap, trim)
                speak_sec = max(0.25, float(timeline) - tail_pad)
                vo_text = narration_fit_to_max_seconds(base, speak_sec, chars_per_second=cps)
                if len(vo_text) < len(base):
                    log.info(
                        "pipeline: TTS narration shortened to fit fixed video length "
                        "(speak budget ≈%.2fs, timeline=%.2fs, raw=%s).",
                        speak_sec,
                        timeline,
                        f"{raw_sec:.2f}s" if raw_sec is not None else "n/a",
                    )
                plan_export["tts_narration_for_video"] = vo_text
                plan_export["tts_speak_budget_seconds"] = round(speak_sec, 3)
                plan_export["tts_timeline_seconds"] = round(float(timeline), 3)
                save_json(
                    inter / "02_generation_plan.json",
                    {**plan_export, "raw": plan.raw},
                )
                save_json(output_dir / "generation_plan.json", plan_export)

                voice_path = audio_dir / "voiceover.mp3"
                log.info("TTS after length fit: %s chars", len(vo_text))
                audio_generator.synthesize_voiceover(
                    vo_text,
                    output_path=voice_path,
                    settings=settings,
                    client=client,
                )
        else:
            log.info("TTS disabled; skipping voiceover synthesis.")
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"TTS failed: {e}") from e

    suffix = "_final_test" if settings.cost_saver_mode else "_final"
    p("step:assembler")
    try:
        exports = assemble_outputs(
            output_dir=output_dir,
            plan=plan,
            image_paths=image_paths,
            raw_video_path=raw_video_path,
            voiceover_path=voice_path,
            logo_path=logo_path,
            settings=settings,
            final_suffix=suffix,
            progress=progress,
        )
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"Assembly failed: {e}") from e
    save_json(inter / "05_assembler_exports.json", {k: str(v) for k, v in exports.items()})

    p("step:quality_checker")
    qc_assets: dict[str, Path] = {}
    if settings.cost_saver_mode:
        qc_assets["poster_a_final"] = exports["poster_a_final"]
        qc_assets["banner_final"] = exports["banner_final"]
    else:
        qc_assets["poster_a_final"] = exports["poster_a_final"]
        if settings.quality_check_poster_b:
            qc_assets["poster_b_final"] = exports["poster_b_final"]
        qc_assets["banner_final"] = exports["banner_final"]
        if settings.quality_check_lifestyle:
            qc_assets["lifestyle"] = exports["lifestyle"]
        if settings.quality_check_video and exports.get("ad_video"):
            try:
                kf = inter / "video_keyframe.png"
                extract_video_keyframe(exports["ad_video"], kf)
                qc_assets["video_keyframe"] = kf
            except Exception as e:
                log.warning("Keyframe extraction skipped: %s", e)

    try:
        report = quality_checker.run_quality_checks(
            profile=profile,
            assets=qc_assets,
            settings=settings,
            client=client,
        )
    except AdFlowError:
        raise
    except Exception as e:
        raise AdFlowError(f"Quality check failed: {e}") from e
    save_json(output_dir / "quality_report.json", report.to_dict())
    save_json(inter / "06_quality_report.json", report.to_dict())

    return {
        "output_dir": str(output_dir),
        "product_profile": str(output_dir / "product_profile.json"),
        "generation_plan": str(output_dir / "generation_plan.json"),
        "quality_report": str(output_dir / "quality_report.json"),
        "exports": {k: str(v) for k, v in exports.items()},
        "raw_video": str(raw_video_path) if raw_video_path else None,
        "video_generation_enabled": settings.enable_video_generation,
        "images": {k: str(v) for k, v in image_paths.items()},
        "voiceover": str(voice_path) if isinstance(voice_path, Path) and voice_path.is_file() else None,
        "quality": report.to_dict(),
    }


__all__ = ["run_adflow"]
