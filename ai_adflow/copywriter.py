from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import OpenAIAPIError
from ai_adflow.logging_utils import get_logger
from ai_adflow.schemas import CopyBlock, CopyPack, GenerationPlan, ImagePrompts, ProductProfile

log = get_logger(__name__)

NO_TEXT_IMAGE_SUFFIX = (
    " The render must contain zero readable symbols: no Latin letters, no Chinese/Japanese/Korean "
    "characters, no digits, no fake UI text, no watermark-like glyphs, no barcode or QR shapes. "
    "Do not draw anything that resembles typography or subtitles. "
    "Leave clean negative space only for post-production text."
)
NO_TEXT_VIDEO_SUFFIX = (
    " Do not burn in captions, logos, or typography; keep frames clean for post graphics. "
    "Do not generate spoken dialogue or narration in the clip (soft ambience only); voiceover is added in post."
)

# Video subject: keep silhouette, shape, and color stable; appended to LLM copy and reference-lock constraints.
_VIDEO_SUBJECT_STABILITY = (
    " The on-screen hero must remain the same physical object as the reference image: keep its outer contour, "
    "overall 3D shape, proportions, and color palette stable in every shot—no hue shift, no silhouette drift, "
    "no morphing into a different product type, no recoloring, no stretching into a different form."
)

# Video generation: subject lock for the reference image; appended by _enhance_image_prompts.
_VIDEO_REFERENCE_LOCK = (
    " The Sora input_reference is the canonical still (saved as video_ref_WxH.png, same pixel size as "
    "creative posters): treat every frame as a strict continuation of that exact product—identical "
    "silhouette, proportions, colors, materials, handle/spout and distinctive parts; only subtle "
    "lighting, camera and environment motion; never replace, morph, or swap in a different model."
)
_VIDEO_SPOKEN_COMPLETE = (
    " If the clip includes spoken voiceover, keep each line short enough to finish fully within the "
    "clip; no cut-off mid-sentence; avoid extra on-frame typography."
)

# Base prompt skeleton for commercial images; after appending LLM creative text, it is still limited by PROMPT_MAX_CHARS.
_CORE_CONSTRAINTS = (
    "no text rendered in the image, no watermark, no distorted product, no cluttered background; "
    "keep the product color, shape, material and key parts consistent."
)

_POSTER_AB_BANNER_EXTRA = (
    "reserve clean negative space for text overlay; avoid placing important visual details in the text-safe area. "
)

_LIFESTYLE_EXTRA = (
    "no text, no logo, no poster layout; realistic lifestyle photography. "
)


def _visual_tokens(profile: ProductProfile) -> dict[str, str]:
    main_color = profile.colors[0] if profile.colors else "neutral authentic product colors"
    material = ", ".join(profile.materials[:5]) if profile.materials else "premium materials"
    parts = [profile.shape_description.strip()] if profile.shape_description else []
    parts.extend(profile.key_components[:5])
    shape_features = ". ".join(p for p in parts if p) or "distinctive product silhouette and proportions"
    return {
        "product_name": profile.product_name.strip() or "product",
        "main_color": main_color,
        "material": material,
        "shape_features": shape_features[:500],
    }


def _poster_a_template(**t: str) -> str:
    return (
        "Premium minimalist product advertising image of {product_name}. Keep the exact product identity, "
        "including {main_color}, {material}, and {shape_features}. Cool gray studio background, refined industrial "
        "design, soft studio lighting, subtle reflection, clean shadow, balanced commercial composition. "
        "Place the product slightly on the right side and reserve clean negative space on the left for headline, "
        "logo and CTA. High-end home appliance advertising, premium, calm, clean, business style. "
        "{extra}{core}"
    ).format(
        **t,
        extra=_POSTER_AB_BANNER_EXTRA,
        core=_CORE_CONSTRAINTS,
    )


def _poster_b_template(**t: str) -> str:
    return (
        "Warm lifestyle advertising image of {product_name}. Keep the exact product identity, including "
        "{main_color}, {material}, and {shape_features}. Cozy modern kitchen, morning golden-hour sunlight, "
        "wooden countertop, ceramic cup nearby, subtle steam, soft shadows, warm domestic atmosphere. "
        "Product remains the visual focus, background should be softly detailed but not messy. "
        "Reserve a clean calm area for text overlay. Realistic lifestyle commercial photography. "
        "{extra}{core}"
    ).format(**t, extra=_POSTER_AB_BANNER_EXTRA, core=_CORE_CONSTRAINTS)


def _lifestyle_template(**t: str) -> str:
    return (
        "Realistic lifestyle photograph of {product_name}. Keep the product identity consistent, including "
        "{main_color}, {material}, and {shape_features}. Natural daylight, modern kitchen counter, clean home "
        "environment, soft depth of field, authentic user-shot feeling but polished. "
        "This should look like a website product scene image, not a poster. "
        "{lx}{core}"
    ).format(
        **t,
        lx=_LIFESTYLE_EXTRA,
        core=_CORE_CONSTRAINTS,
    )


def _banner_template(**t: str) -> str:
    return (
        "16:9 minimalist website hero banner for {product_name}. Keep the exact product identity, including "
        "{main_color}, {material}, and {shape_features}. Product positioned on the right third of the frame, "
        "large clean negative space on the left half for headline, CTA and logo. Soft premium background, "
        "subtle gradient, clean modern commercial style, visually balanced. "
        "{extra}{core}"
    ).format(**t, extra=_POSTER_AB_BANNER_EXTRA, core=_CORE_CONSTRAINTS)


_COST_SAVER_TAIL = (
    "Keep product identity (color, shape, material); preserve scene style and composition; "
    "reserve clean negative space for post text overlay where applicable; "
    "no text rendered in the image, no watermark, no distorted product."
)


def _budget_clip(text: str, limit: int | None) -> str:
    """In cost-saver mode, preserve the core constraint sentence at the end as much as possible."""
    if limit is None or len(text) <= limit:
        return text
    tail = " " + _COST_SAVER_TAIL
    if len(tail) + 12 >= limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    head_len = limit - len(tail) - 3
    head = text[:head_len].rsplit(" ", 1)[0] if head_len > 40 else text[:head_len]
    return head.rstrip() + " …" + tail


def _compact_body(text: str, *, max_chars: int = 128, max_sentences: int = 2) -> str:
    """For poster text overlay: keep at most two sentences and do not exceed max_chars."""
    t = " ".join((text or "").split())
    if not t:
        return t
    chunks = re.split(r"(?<=[.!?。！？])\s+", t)
    chunks = [c.strip() for c in chunks if c.strip()]
    if not chunks:
        chunks = [t]
    out = " ".join(chunks[:max_sentences]).strip()
    if len(out) > max_chars:
        out = _truncate_body_hard(out, max_chars)
    return out


def _truncate_body_hard(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    limit = max(8, max_chars - 1)
    cut = s[:limit].rstrip()
    letters = sum(1 for c in cut if "A" <= c <= "Z" or "a" <= c <= "z")
    if letters / max(len(cut), 1) > 0.35 and " " in cut:
        sp = cut.rfind(" ")
        if sp > int(limit * 0.45):
            cut = cut[:sp].rstrip(",;:")
    return cut + "…"


def _tighten_copy_block(block: CopyBlock, *, max_body_sentences: int = 2) -> CopyBlock:
    return CopyBlock(
        tagline=block.tagline.strip(),
        body=_compact_body(block.body, max_sentences=max_body_sentences),
        cta=block.cta.strip(),
    )


def _merge_llm_flair(base: str, flair: str, limit: int | None) -> str:
    flair = (flair or "").strip()
    if not flair:
        return _budget_clip(base, limit)
    glue = " Additional creative direction: "
    cand = base + glue + flair[:180]
    return _budget_clip(cand, limit)


def _enhance_image_prompts(
    profile: ProductProfile,
    img_raw: dict[str, Any],
    settings: Settings,
) -> ImagePrompts:
    tok = _visual_tokens(profile)
    lim = settings.prompt_max_chars if settings.cost_saver_mode else None

    pa = _merge_llm_flair(_poster_a_template(**tok), str(img_raw.get("poster_a", "")), lim)
    pb = _merge_llm_flair(_poster_b_template(**tok), str(img_raw.get("poster_b", "")), lim)
    ls = _merge_llm_flair(_lifestyle_template(**tok), str(img_raw.get("lifestyle", "")), lim)
    bn = _merge_llm_flair(_banner_template(**tok), str(img_raw.get("banner", "")), lim)
    raw_vid = str(img_raw.get("video", "") or "").strip()
    raw_vid = (
        raw_vid + " " + _VIDEO_SUBJECT_STABILITY + " " + _VIDEO_REFERENCE_LOCK + " " + _VIDEO_SPOKEN_COMPLETE
    ).strip()
    trim = float(settings.video_trim_output_seconds)
    if trim <= 3:
        raw_vid = (
            raw_vid
            + " Very short single-take motion (~2 seconds of screen time), silent product hero, "
            "one simple camera move, no dialogue or lip-sync implied."
        ).strip()
    elif trim >= 5.5:
        raw_vid = (
            raw_vid
            + " Multi-beat commercial motion (~8 seconds total): at least 3 cohesive scenes "
            "(e.g. premium studio hero, warm lifestyle context, macro product detail or brand beat) "
            "with clean cinematic cuts or tasteful transitions between beats; continuous polished "
            "camera work; silent ad, no burned-in typography or dialogue."
        ).strip()
    vid = _clip_prompt(raw_vid, lim, suffix=NO_TEXT_VIDEO_SUFFIX)
    return ImagePrompts(poster_a=pa, poster_b=pb, lifestyle=ls, banner=bn, video=vid)


def _clip_prompt(p: str, limit: int | None, *, suffix: str) -> str:
    p = (p + suffix).strip()
    if limit is None or len(p) <= limit:
        return p
    base = p[: max(0, limit - 3)].rstrip()
    return base + "…"


def _extract_json_text(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    return json.loads(content)


SYSTEM = (
    "You are an advertising copy chief. Output ONLY JSON with: "
    "copies: { professional, emotional, promotional }, each { tagline, body, cta } (strings); "
    "image_prompts: { poster_a, poster_b, lifestyle, banner, video } (strings); "
    "voiceover_script (string, <=120 words, spoken tone). "
    "LANGUAGE (critical): The product profile JSON may be in any language, but you MUST output "
    "ALL human-readable marketing strings in English only (Latin letters): every copies.*.tagline, "
    "copies.*.body, copies.*.cta, and voiceover_script must be natural English suitable for global ads. "
    "Do not output Chinese, Japanese, Korean, or other non-Latin scripts in those fields. "
    "VIDEO TTS (critical): The final ad video reads aloud ONLY copies.professional.body (first sentence, after tightening). "
    "Write copies.professional.body as exactly ONE concise English sentence (~120 characters max), natural when spoken; "
    "this is the narration the user sees under copies.professional.body in the exported JSON. "
    "Field voiceover_script is NOT sent to video TTS; keep it optional or aligned with professional.body for human review only. "
    "For each copy block, keep tagline punchy (<=12 words). "
    "Keep emotional/promotional bodies tight: at most two short sentences and under 130 characters where possible; "
    "professional.body must stay a single sentence for TTS. "
    "Image prompts must be written in English, describe visuals only, and must explicitly forbid any printed or painted "
    "text, numbers, logos, watermarks, UI, subtitles, or glyph-like shapes in the final render."
)


def build_generation_plan(
    profile: ProductProfile,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> GenerationPlan:
    settings = settings or get_settings()
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )

    user = json.dumps(profile.to_dict(), ensure_ascii=False)
    try:
        resp = client.chat.completions.create(
            model=settings.openai_text_model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Create ad copy and image/video prompts from this product profile JSON:\n"
                        f"{user}\n"
                        "All copy fields and voiceover_script must be English only (see system rules). "
                        "copies.professional.body must be a single short sentence (it is the only video TTS line). "
                        "When a real product reference photo is supplied downstream, image prompts must "
                        "describe scenes where the hero product matches that photo (no invented product). "
                        "poster_a: premium brand visual poster, bold layout, generous margins. "
                        "poster_b: cinematic storytelling scene featuring the product mood. "
                        "lifestyle: natural in-context lifestyle photo with the product. "
                        "banner: wide social banner composition with strong focal subject off-center. "
                        "video: ~8 second multi-scene ad motion with clear transitions (studio beat, "
                        "lifestyle beat, hero close/detail), coherent lighting and camera grammar; "
                        "describe only visuals, no burned-in text or subtitles."
                    ),
                },
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=settings.max_output_tokens_copywriter,
        )
    except Exception as e:
        raise OpenAIAPIError(f"Copywriter chat failed: {e}") from e
    raw_txt = resp.choices[0].message.content
    if not raw_txt:
        raise OpenAIAPIError("Empty copywriter response")
    try:
        data = _extract_json_text(raw_txt)
    except json.JSONDecodeError as e:
        raise OpenAIAPIError(f"Copywriter JSON invalid: {e}") from e

    try:
        copies_raw = data["copies"]
        img_raw = data["image_prompts"]
        vo = str(data.get("voiceover_script", "")).strip()
        copies = CopyPack(
            professional=_tighten_copy_block(
                CopyBlock(**copies_raw["professional"]),
                max_body_sentences=1,
            ),
            emotional=_tighten_copy_block(CopyBlock(**copies_raw["emotional"])),
            promotional=_tighten_copy_block(CopyBlock(**copies_raw["promotional"])),
        )
        prompts = _enhance_image_prompts(profile, img_raw, settings)
    except (KeyError, TypeError) as e:
        raise OpenAIAPIError(f"Copywriter JSON schema mismatch: {e}") from e

    if not vo:
        vo = (
            f"{copies.professional.tagline}. {copies.professional.body} "
            f"{copies.professional.cta}"
        )

    log.info("copywriter: generated plan with voiceover length=%s chars", len(vo))
    return GenerationPlan(copies=copies, image_prompts=prompts, voiceover_script=vo, raw=data)
