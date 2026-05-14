from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import OpenAIAPIError
from ai_adflow.logging_utils import get_logger
from ai_adflow.schemas import ProductProfile, QualityReport

log = get_logger(__name__)


def _b64_image(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _unwrap_markdown_fence(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    return content


def _strip_to_first_object(s: str) -> str:
    """Drop explanatory text before the first {."""
    s = s.strip()
    i = s.find("{")
    return s[i:] if i >= 0 else s


def _balance_incomplete_json(s: str) -> str:
    """
    Best-effort repair for incomplete JSON caused by max_tokens truncation or unescaped newlines inside detail fields.
    Typical case: Unterminated string. Add a closing quote at EOF, then complete ] and } according to the stack.
    """
    stack: list[str] = []
    in_string = False
    escape = False
    i = 0
    while i < len(s):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
        elif c == "{":
            stack.append("}")
        elif c == "[":
            stack.append("]")
        elif c in "}]":
            if stack and stack[-1] == c:
                stack.pop()
        i += 1

    out = s
    if in_string:
        # The string ends before EOF with an unfinished backslash escape, for example when truncated at "...\.
        if escape and len(out) > 0 and out[-1] == "\\":
            out = out[:-1]
        out += '"'
    while stack:
        out += stack.pop()
    return out


def _normalize_json_string_newlines(s: str) -> str:
    """
    Replace bare newlines inside JSON string values with \\n    because models may occasionally write real newlines even in json_object mode.
    Only process content inside quoted strings to avoid damaging the structure.
    """
    parts: list[str] = []
    i = 0
    n = len(s)
    in_string = False
    escape = False
    while i < n:
        c = s[i]
        if not in_string:
            parts.append(c)
            if c == '"':
                in_string = True
                escape = False
            i += 1
            continue
        if escape:
            parts.append(c)
            escape = False
            i += 1
            continue
        if c == "\\":
            parts.append(c)
            escape = True
            i += 1
            continue
        if c == '"':
            parts.append(c)
            in_string = False
            i += 1
            continue
        if c in "\r\n":
            parts.append("\\n")
            if c == "\r" and i + 1 < n and s[i + 1] == "\n":
                i += 2
            else:
                i += 1
            continue
        parts.append(c)
        i += 1
    return "".join(parts)


def _chop_until_parse(s: str, *, max_trim: int = 5000) -> dict[str, Any] | None:
    """
    Trim character by character from the end, then normalize/balance. This handles cases where the model writes half a token at the end of JSON,
    or where truncation lands inside a quote or backslash escape.
    """
    s0 = s.rstrip()
    for trim in range(0, min(max_trim, len(s0)) + 1):
        chunk = s0 if trim == 0 else s0[: len(s0) - trim]
        if not chunk:
            break
        builders = (
            lambda c: _balance_incomplete_json(_normalize_json_string_newlines(c)),
            lambda c: _balance_incomplete_json(c),
            lambda c: _normalize_json_string_newlines(c),
            lambda c: c,
        )
        for b in builders:
            cand = b(chunk)
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                continue
    return None


def _fallback_quality_report(raw: str, err: str) -> dict[str, Any]:
    """Return a conservative structure when parsing completely fails, so the entire pipeline does not crash."""
    m = re.search(r'"passed"\s*:\s*(true|false)', raw, re.I)
    passed = bool(m and m.group(1).lower() == "true")
    snippet = raw[:500].replace("\n", "\\n")
    return {
        "passed": passed,
        "checks": [
            {
                "id": "json_parse",
                "label": "Vision response format",
                "passed": False,
                "detail": (
                    "The model-returned JSON still could not be parsed after automatic repair. Increase OPENAI_MAX_OUTPUT_TOKENS_QUALITY or retry."
                    f" parse_error={err!s} head={snippet!r}"
                ),
            }
        ],
        "retry_suggestion": "Increase OPENAI_MAX_OUTPUT_TOKENS_QUALITY and rerun, or simplify the quality prompt output.",
        "design_score": None,
        "readability_score": None,
        "composition_score": None,
        "_parse_failed": True,
        "_parse_error": err,
    }


def _sanitize_checks(checks: Any, *, max_detail: int = 220) -> list[dict[str, Any]]:
    """Deduplicate by id and truncate overly long detail fields to avoid occasional duplicate blocks from the model."""
    if not isinstance(checks, list):
        return []
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for i, item in enumerate(checks):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id", "")).strip() or f"check_{i}"
        if cid in seen:
            continue
        seen.add(cid)
        row = dict(item)
        det = row.get("detail")
        if isinstance(det, str) and len(det) > max_detail:
            row["detail"] = det[: max_detail - 1] + "…"
        out.append(row)
    return out


def _extract_json(content: str) -> dict[str, Any]:
    content = _unwrap_markdown_fence(content)
    content = _strip_to_first_object(content)

    attempts: list[tuple[str, str]] = [
        ("direct", content),
        ("normalize_newlines", _normalize_json_string_newlines(content)),
        ("balance", _balance_incomplete_json(content)),
        ("normalize+balance", _balance_incomplete_json(_normalize_json_string_newlines(content))),
    ]

    last_err: json.JSONDecodeError | None = None
    for label, cand in attempts:
        try:
            data = json.loads(cand)
            if label != "direct":
                log.warning("quality_checker: JSON parsed after recovery step=%s", label)
            return data
        except json.JSONDecodeError as e:
            last_err = e

    chopped = _chop_until_parse(content)
    if chopped is not None:
        log.warning("quality_checker: JSON parsed after trailing-chop recovery")
        return chopped

    err_msg = str(last_err) if last_err else "unknown JSON error"
    log.error("quality_checker: JSON unrecoverable, using fallback. err=%s", err_msg)
    return _fallback_quality_report(content, err_msg)


SYSTEM = (
    "You are a strict ad QA reviewer for commercial advertising assets. Return ONLY JSON with keys: "
    "passed (boolean), checks (array of {id,label,passed,detail}), "
    "retry_suggestion (string or null), "
    "design_score (integer 1-10 or null), readability_score (integer 1-10 or null), "
    "composition_score (integer 1-10 or null). "
    "Evaluate: product consistency vs profile (color, shape, material, key parts); "
    "reasonable logo placement; balanced composition; sufficient negative space; "
    "commercial polish vs rough AI sketch. "
    "Typography rubric (critical): poster/banner finals often include **intentionally composited** "
    "marketing copy (headline/body/CTA in Chinese, English, or other languages). That overlay is "
    "EXPECTED output, not a defect. For the check id `wrong_text_watermarks`, set passed=true unless "
    "you see **unwanted** issues such as: stock/AI watermarks, hallucinated random glyphs in the base "
    "render, unintended burned-in subtitles/UI in the generated scene, QR/barcode noise, or gibberish. "
    "Do **not** fail `wrong_text_watermarks` simply because localized overlay text exists. "
    "Use `text_readability` for whether that intentional overlay is legible and not badly occluded; "
    "use composition checks for overlap between hero product and copy regions. "
    "Product surface markings: factory marks, engraved model names, or small regulatory text that "
    "plausibly belong on the real product (or match the supplied reference photo) are acceptable; "
    "do not fail product_consistency, wrong_text_watermarks, or logo_placement solely because a "
    "small OEM mark differs from the marketing brand name in ProductProfile unless it is clearly "
    "random AI gibberish or a floating watermark unrelated to the object surface. "
    "If a numeric score is uncertain, set it to null. "
    "Each checks[].detail must be a single-line string under 220 characters; use \\n in JSON if needed "
    "(no raw newlines inside string values). Keep the total JSON compact."
)


def run_quality_checks(
    *,
    profile: ProductProfile,
    assets: dict[str, Path],
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> QualityReport:
    settings = settings or get_settings()
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )

    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "ProductProfile JSON:\n"
                f"{json.dumps(profile.to_dict(), ensure_ascii=False)}\n"
                "Evaluate the attached creative assets with emphasis on: (1) product vs profile consistency, "
                "(2) unwanted watermarks / hallucinated text in the **base render** (see system rubric: "
                "intentional headline/body/CTA overlay is NOT a failure), (3) legibility of that intentional overlay, "
                "(4) logo placement, (5) composition and negative space vs product-copy overlap, "
                "(6) commercial polish vs rough AI sketch. "
                "Prefer stable check ids when possible: product_consistency, wrong_text_watermarks, text_readability, "
                "logo_placement, composition, commercial_polish. "
                "Populate design_score, readability_score, composition_score when you can justify them; otherwise null."
            ),
        }
    ]
    for key, p in assets.items():
        if p.is_file():
            user_parts.append({"type": "text", "text": f"Asset key: {key}"})
            user_parts.append({"type": "image_url", "image_url": {"url": _b64_image(p)}})

    try:
        resp = client.chat.completions.create(
            model=settings.openai_vision_model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_parts},
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=settings.max_output_tokens_quality,
        )
    except Exception as e:
        log.warning("Quality primary vision failed, trying fallback model: %s", e)
        try:
            resp = client.chat.completions.create(
                model=settings.openai_vision_fallback_model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_parts},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=settings.max_output_tokens_quality,
            )
        except Exception as e2:
            raise OpenAIAPIError(f"Quality checker failed: {e2}") from e2

    txt = resp.choices[0].message.content
    if not txt:
        raise OpenAIAPIError("Empty quality response")
    data = _extract_json(txt)
    cleaned = _sanitize_checks(data.get("checks"))
    data["checks"] = cleaned
    if cleaned:
        data["passed"] = all(bool(c.get("passed", False)) for c in cleaned)

    report = QualityReport(
        passed=bool(data.get("passed", False)),
        checks=cleaned,
        retry_suggestion=data.get("retry_suggestion"),
        raw=data,
    )
    log.info("quality_checker: passed=%s", report.passed)
    return report
