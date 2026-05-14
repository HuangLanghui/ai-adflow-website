from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Callable

from openai import OpenAI
from PIL import Image

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import OpenAIAPIError
from ai_adflow.logging_utils import get_logger
from ai_adflow.schemas import ImagePrompts

log = get_logger(__name__)

_SIZE_RE = re.compile(r"^(\d+)\s*x\s*(\d+)$", re.IGNORECASE)


def _parse_size(size: str) -> tuple[int, int]:
    m = _SIZE_RE.match(size.strip())
    if not m:
        raise ValueError(f"unparseable size: {size!r}")
    return int(m.group(1)), int(m.group(2))


def _prepare_reference_for_edit(src: Path, size: str, work_dir: Path) -> Path:
    """Resize the product photo to the requested WxH RGB size for images.edit; the API is size-sensitive."""
    tw, th = _parse_size(size)
    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / f"product_ref_{tw}x{th}.png"
    with Image.open(src) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg.resize((tw, th), Image.Resampling.LANCZOS)
        im.save(out, format="PNG")
    log.info("image_generator: prepared edit reference %s -> %s", src.resolve(), out)
    return out


def _decode_save(b64: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.standard_b64decode(b64))


def _generate_one(
    client: OpenAI,
    *,
    model: str,
    prompt: str,
    size: str,
    quality: str,
    n: int,
) -> bytes:
    try:
        resp = client.images.generate(
            model=model,
            prompt=prompt,
            size=size,
            quality=quality,
            n=n,
        )
    except Exception as e:
        raise OpenAIAPIError(f"images.generate failed (size={size}): {e}") from e
    if not resp.data:
        raise OpenAIAPIError("images.generate returned no data")
    item = resp.data[0]
    if item.b64_json:
        return base64.standard_b64decode(item.b64_json)
    if item.url:
        raise OpenAIAPIError("Unexpected image URL response; expected b64_json.")
    raise OpenAIAPIError("Image payload missing b64_json")


def _edit_one(
    client: OpenAI,
    *,
    model: str,
    image_path: Path,
    prompt: str,
    size: str,
    quality: str,
) -> bytes:
    try:
        with image_path.open("rb") as fh:
            resp = client.images.edit(
                model=model,
                image=[fh],
                prompt=prompt,
                size=size,
                quality=quality,
            )
    except Exception as e:
        raise OpenAIAPIError(f"images.edit failed (size={size}): {e}") from e
    if not resp.data:
        raise OpenAIAPIError("images.edit returned no data")
    item = resp.data[0]
    if item.b64_json:
        return base64.standard_b64decode(item.b64_json)
    raise OpenAIAPIError("Edit payload missing b64_json")


def generate_creative_images(
    prompts: ImagePrompts,
    *,
    product_image_path: Path | None,
    output_dir: Path,
    settings: Settings | None = None,
    client: OpenAI | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    settings = settings or get_settings()
    client = client or OpenAI(
        api_key=settings.openai_api_key, timeout=settings.openai_timeout_sec
    )
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ref_work = output_dir / "intermediate" / "image_ref"

    size_candidates = [settings.openai_image_size, *settings.openai_image_size_fallbacks]

    def run_for(key: str, prompt: str, filename: str) -> Path:
        if progress:
            progress(f"image:{key}")
        last_err: Exception | None = None
        for size in size_candidates:
            try:
                if product_image_path and product_image_path.is_file():
                    edit_prefix = (
                        "Use the provided reference image as the real product: preserve its exact "
                        "shape, colors, materials, proportions, and distinctive details. "
                    )
                    full_prompt = edit_prefix + prompt
                    log.info(
                        "image_generator: %s using images.edit ref=%s size=%s",
                        key,
                        product_image_path.resolve(),
                        size,
                    )
                    if size.strip().lower() == "auto":
                        ref_img = product_image_path.resolve()
                        log.warning(
                            "image_generator: OPENAI_IMAGE_SIZE is 'auto'; "
                            "using original file without resize for edit."
                        )
                    else:
                        ref_img = _prepare_reference_for_edit(
                            product_image_path, size, ref_work
                        )
                    data = _edit_one(
                        client,
                        model=settings.openai_image_model,
                        image_path=ref_img,
                        prompt=full_prompt,
                        size=size,
                        quality=settings.openai_image_quality,
                    )
                else:
                    log.info("image_generator: %s using images.generate (no product ref)", key)
                    data = _generate_one(
                        client,
                        model=settings.openai_image_model,
                        prompt=prompt,
                        size=size,
                        quality=settings.openai_image_quality,
                        n=settings.openai_image_n,
                    )
                out = img_dir / filename
                out.write_bytes(data)
                log.info("image_generator: wrote %s using size=%s", out, size)
                return out
            except Exception as e:
                last_err = e
                log.warning("image_generator: size=%s failed: %s", size, e)
        raise OpenAIAPIError(
            f"All image size candidates failed for {key}",
            details={"last_error": str(last_err)},
        ) from last_err

    paths = {
        "poster_a": run_for("poster_a", prompts.poster_a, "poster_a.png"),
        "poster_b": run_for("poster_b", prompts.poster_b, "poster_b.png"),
        "lifestyle": run_for("lifestyle", prompts.lifestyle, "lifestyle.png"),
        "banner": run_for("banner", prompts.banner, "banner.png"),
    }
    return paths
