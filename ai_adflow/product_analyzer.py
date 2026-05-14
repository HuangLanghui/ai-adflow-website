from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

from openai import OpenAI

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import OpenAIAPIError
from ai_adflow.logging_utils import get_logger
from ai_adflow.schemas import ProductProfile

log = get_logger(__name__)


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "image/png"


def _image_data_url(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"data:{_guess_mime(path)};base64,{b64}"


def _extract_json_text(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise OpenAIAPIError(f"Model did not return valid JSON: {e}") from e


SYSTEM = (
    "You are a senior product visual analyst for advertising. "
    "Return ONLY a single JSON object with keys: "
    "product_name (string), brand_name (string or null), colors (string[]), "
    "materials (string[]), shape_description (string), key_components (string[]), "
    "style_keywords (string[]), negative_constraints (string[]), summary (string). "
    "negative_constraints lists things to avoid in generated imagery (e.g. wrong colors, "
    "extra logos, human faces, illegible text overlays)."
)


def _user_text(product_name: str, brand_name: str | None) -> str:
    parts = [f"Product name: {product_name}"]
    if brand_name:
        parts.append(f"Brand name: {brand_name}")
    parts.append(
        "Analyze the product for downstream ad creatives. "
        "Be specific about colors, materials, silhouette/shape, distinctive parts, "
        "and aesthetic style keywords suitable for photography prompts."
    )
    return "\n".join(parts)


def _finalize_profile(data: dict[str, Any], brand_name: str | None) -> ProductProfile:
    prof = ProductProfile.from_dict(data)
    if brand_name:
        prof.brand_name = brand_name
    return prof


def analyze_product(
    *,
    product_name: str,
    brand_name: str | None,
    product_image_path: Path | None,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> ProductProfile:
    settings = settings or get_settings()
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": _user_text(product_name, brand_name)}]
    if product_image_path and product_image_path.is_file():
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(Path(product_image_path))},
            }
        )

    def _call(model: str, content: list[dict[str, Any]]) -> dict[str, Any]:
        log.info("product_analyzer: calling model=%s vision_items=%s", model, len(content) - 1)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": content},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=settings.max_output_tokens_analyzer,
            )
        except Exception as e:
            raise OpenAIAPIError(f"OpenAI chat completion failed: {e}") from e
        choice = resp.choices[0].message.content
        if not choice:
            raise OpenAIAPIError("Empty analyzer response")
        data = _extract_json_text(choice)
        data.setdefault("product_name", product_name)
        if brand_name is not None:
            data.setdefault("brand_name", brand_name)
        return data

    errors: list[str] = []
    if product_image_path and product_image_path.is_file():
        for label, model in (
            ("vision_primary", settings.openai_vision_model),
            ("vision_fallback", settings.openai_vision_fallback_model),
        ):
            try:
                data = _call(model, user_content)
                return _finalize_profile(data, brand_name)
            except Exception as e:
                errors.append(f"{label}:{e}")
                log.warning("Analyzer attempt %s failed: %s", label, e)
        text_only = [{"type": "text", "text": _user_text(product_name, brand_name)}]
        try:
            data = _call(settings.openai_vision_fallback_model, text_only)
            return _finalize_profile(data, brand_name)
        except Exception as e:
            errors.append(f"text_only:{e}")
            raise OpenAIAPIError(
                "Product analysis failed after vision attempts + text-only.",
                details={"errors": errors},
            ) from e

    text_only = [{"type": "text", "text": _user_text(product_name, brand_name)}]
    data = _call(settings.openai_text_model, text_only)
    return _finalize_profile(data, brand_name)
