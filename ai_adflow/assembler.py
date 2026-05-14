from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from ai_adflow.config import Settings, get_settings
from ai_adflow.exceptions import AssetError
from ai_adflow.logging_utils import get_logger
from ai_adflow.schemas import CopyBlock, GenerationPlan
from ai_adflow.utils_io import subclip_compat

log = get_logger(__name__)

# Relative volume for mixing the original Sora ambient audio into the final video; voiceover and BGM remain separate tracks.
_SORA_ORIGINAL_MIX_VOLUME = 0.55

try:
    from moviepy.editor import (
        AudioFileClip,
        CompositeAudioClip,
        CompositeVideoClip,
        ImageClip,
        VideoFileClip,
    )
except Exception:  # pragma: no cover
    from moviepy import (  # type: ignore[no-redef]
        AudioFileClip,
        CompositeAudioClip,
        CompositeVideoClip,
        ImageClip,
        VideoFileClip,
    )

try:
    from moviepy import concatenate_videoclips
except ImportError:  # pragma: no cover
    from moviepy.video.compositing.CompositeVideoClip import (  # type: ignore[no-redef]
        concatenate_videoclips,
    )


def _freeze_extend_clip(base_clip, freeze_seconds: float):
    """Use the final frame as a still image at the end to extend the duration so the voiceover can finish."""
    if freeze_seconds <= 0.01:
        return base_clip
    dur = float(base_clip.duration)
    t_snap = max(0.0, dur - 0.05)
    freeze = base_clip.to_ImageClip(t=t_snap, duration=freeze_seconds)
    return concatenate_videoclips([base_clip, freeze], method="chain")


def _mp_with_duration(clip, duration: float):
    """MoviePy 2: with_duration; older versions: set_duration."""
    fn = getattr(clip, "with_duration", None)
    if callable(fn):
        return fn(duration)
    return clip.set_duration(duration)  # type: ignore[attr-defined,no-any-return]


def _mp_with_position(clip, pos):
    """MoviePy 2: with_position; older versions: set_position."""
    fn = getattr(clip, "with_position", None)
    if callable(fn):
        return fn(pos)
    return clip.set_position(pos)  # type: ignore[attr-defined,no-any-return]


def _mp_strip_video_audio(clip):
    """MoviePy 2: without_audio; older versions: set_audio(None)."""
    fn = getattr(clip, "without_audio", None)
    if callable(fn):
        return fn()
    return clip.set_audio(None)  # type: ignore[attr-defined,no-any-return]


def _mp_attach_video_audio(clip, audio):
    """MoviePy 2: with_audio; older versions: set_audio."""
    fn = getattr(clip, "with_audio", None)
    if callable(fn):
        return fn(audio)
    return clip.set_audio(audio)  # type: ignore[attr-defined,no-any-return]


def _mp_composite_audio_duration(clip, duration: float):
    """For CompositeAudioClip and similar objects, use with_duration / set_duration consistently."""
    fn = getattr(clip, "with_duration", None)
    if callable(fn):
        return fn(duration)
    return clip.set_duration(duration)  # type: ignore[attr-defined,no-any-return]


def _mp_scale_volume(clip, factor: float):
    """MoviePy 2: with_volume_scaled; older versions: volumex."""
    fn = getattr(clip, "with_volume_scaled", None)
    if callable(fn):
        return fn(factor)
    return clip.volumex(factor)  # type: ignore[attr-defined,no-any-return]


def _sora_audio_for_timeline(full_clip, main_len: float, timeline_dur: float, scale: float):
    """Extract the audio segment synchronized with the raw video. Use silence during the final frozen-frame tail to reach timeline_dur."""
    aud = getattr(full_clip, "audio", None)
    if aud is None:
        return None
    try:
        take = min(float(aud.duration), float(main_len), float(timeline_dur))
        if take < 0.05:
            return None
        sa = subclip_compat(aud, 0, take)
        sa = _mp_scale_volume(sa, scale)
        gap = float(timeline_dur) - float(sa.duration)
        if gap > 0.05:
            try:
                import numpy as np
                from moviepy.audio.AudioClip import AudioArrayClip, concatenate_audioclips

                fps = 44100
                n = max(2, int(gap * fps))
                tail = AudioArrayClip(np.zeros((n, 2), dtype=np.float32), fps=fps)
                tail = subclip_compat(tail, 0, min(gap, float(tail.duration)))
                sa = concatenate_audioclips([sa, tail])
            except Exception as e:
                log.warning("Sora audio tail pad skipped: %s", e)
        return subclip_compat(sa, 0, float(timeline_dur))
    except Exception as e:
        log.warning("Sora audio track build failed: %s", e)
        return None


# (x_frac, y_frac, w_frac, h_frac) relative to the full image
_SAFE: dict[str, tuple[float, float, float, float]] = {
    "poster_a": (0.08, 0.14, 0.40, 0.70),
    "poster_b": (0.07, 0.09, 0.43, 0.52),
    "banner": (0.06, 0.16, 0.42, 0.68),
}


def get_text_safe_area(template_name: str, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    W, H = image_size
    xf, yf, wf, hf = _SAFE.get(template_name, _SAFE["poster_a"])
    x = int(W * xf)
    y = int(H * yf)
    w = int(W * wf)
    h = int(H * hf)
    w = max(32, min(w, W - x - 4))
    h = max(32, min(h, H - y - 4))
    return x, y, w, h


def estimate_region_brightness(im: Image.Image, bbox: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bbox
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im.width, x1), min(im.height, y1)
    if x1 <= x0 or y1 <= y0:
        return 128.0
    crop = im.crop((x0, y0, x1, y1)).convert("L")
    px = crop.getdata()
    n = len(px)
    return float(sum(px)) / float(n) if n else 128.0


def choose_text_color(im: Image.Image, bbox: tuple[int, int, int, int]) -> tuple[int, int, int]:
    b = estimate_region_brightness(im, bbox)
    if b < 130:
        return (255, 255, 255)
    return (28, 28, 28)


def _truetype_safe(path: str | Path, size: int) -> ImageFont.FreeTypeFont | None:
    ps = str(path)
    try:
        if ps.lower().endswith((".ttc", ".otc")):
            return ImageFont.truetype(ps, size=size, index=0)
        return ImageFont.truetype(ps, size=size)
    except Exception:
        return None


def _font_candidates(settings: Settings) -> list[str | Path]:
    out: list[str | Path] = []
    if settings.assembler_font_path:
        out.append(settings.assembler_font_path)
    out.extend(
        [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhl.ttc",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]
    )
    return out


def _first_resolved_font_path(settings: Settings) -> str | None:
    for p in _font_candidates(settings):
        if Path(p).is_file():
            return str(p)
    return None


def _load_font_at_size(size: int, settings: Settings) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _font_candidates(settings):
        f = _truetype_safe(p, size)
        if f is not None:
            return f
    log.warning("assembler: no usable font file; using PIL default")
    return ImageFont.load_default()


def _mostly_latin(text: str) -> bool:
    t = text.replace(" ", "").replace("\n", "")
    if not t:
        return True
    return sum(1 for c in t if ord(c) < 128) / len(t) >= 0.55


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int | None = None,
) -> list[str]:
    text = text.replace("\n", " ").strip()
    if not text:
        return []
    if _mostly_latin(text):
        words = text.split()
        lines: list[str] = []
        cur: list[str] = []
        for w in words:
            trial = (" ".join(cur + [w])).strip()
            bbox = draw.textbbox((0, 0), trial, font=font)
            if bbox[2] - bbox[0] <= max_width:
                cur.append(w)
            else:
                if cur:
                    lines.append(" ".join(cur))
                    cur = [w]
                else:
                    lines.append(w[: max(8, max_width // 12)])
                if max_lines and len(lines) >= max_lines:
                    break
        if (not max_lines or len(lines) < max_lines) and cur:
            lines.append(" ".join(cur))
        if max_lines:
            lines = lines[:max_lines]
        return lines

    lines = []
    current = ""
    for ch in text:
        if ch == " " and not current:
            continue
        trial = current + ch
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = trial
        else:
            if current:
                lines.append(current.rstrip())
                if max_lines and len(lines) >= max_lines:
                    break
            current = "" if ch.isspace() else ch
    if (not max_lines or len(lines) < max_lines) and current:
        lines.append(current.rstrip())
    if max_lines:
        lines = lines[:max_lines]
    return lines


def fit_font_sizes(
    tagline: str,
    body: str,
    settings: Settings,
    inner_w: int,
    inner_h: int,
    template: str,
    canvas_h: int,
) -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont, list[str], list[str]]:
    meas = Image.new("RGB", (max(inner_w, 80), max(inner_h, 80)), (220, 220, 220))
    draw = ImageDraw.Draw(meas)
    H_ref = max(canvas_h, 1)
    if template == "banner":
        title0, body0, cta0 = int(H_ref * 0.08), int(H_ref * 0.03), int(H_ref * 0.027)
    else:
        title0 = int(H_ref * 0.0575)
        body0 = int(H_ref * 0.023)
        cta0 = int(H_ref * 0.02)
    min_title, min_body, min_cta = max(12, title0 // 3), max(10, body0 // 3), max(10, cta0 // 3)

    title_sz, body_sz, cta_sz = title0, body0, cta0
    tag_lines, body_lines = [], []

    for _ in range(28):
        ft = _load_font_at_size(title_sz, settings)
        fb = _load_font_at_size(body_sz, settings)
        fc = _load_font_at_size(cta_sz, settings)
        tag_lines = wrap_text(draw, tagline, ft, inner_w, max_lines=2)
        body_lines = wrap_text(draw, body[:800], fb, inner_w, max_lines=4)

        lh_t = int(getattr(ft, "size", title_sz) * 1.22)
        lh_b = int(getattr(fb, "size", body_sz) * 1.25)
        gap = int(H_ref * 0.015)
        text_h = len(tag_lines) * lh_t + gap + len(body_lines) * lh_b + gap + int(cta_sz * 2.4)
        if text_h <= inner_h * 0.92:
            return ft, fb, fc, tag_lines, body_lines
        if body_sz > min_body:
            body_sz -= 1
        elif title_sz > min_title:
            title_sz -= 1
        elif cta_sz > min_cta:
            cta_sz -= 1
        else:
            fb2 = _load_font_at_size(body_sz, settings)
            body_lines = wrap_text(draw, body[:800] + "…", fb2, inner_w, max_lines=4)
            return ft, fb2, fc, tag_lines, body_lines

    ft = _load_font_at_size(title_sz, settings)
    fb = _load_font_at_size(body_sz, settings)
    fc = _load_font_at_size(cta_sz, settings)
    return ft, fb, fc, tag_lines, wrap_text(draw, body[:800], fb, inner_w, max_lines=4)


def draw_text_backplate(
    overlay: Image.Image,
    template: str,
    safe: tuple[int, int, int, int],
    W: int,
    H: int,
    base_rgb: Image.Image,
) -> None:
    sx, sy, sw, sh = safe
    if template == "poster_a":
        gw = min(int(W * 0.48), sx + sw + int(W * 0.03))
        grad = Image.new("RGBA", (gw, H), (0, 0, 0, 0))
        px = grad.load()
        for x in range(gw):
            a = int(92 * (1.0 - x / max(gw - 1, 1)))
            for yy in range(H):
                px[x, yy] = (0, 0, 0, min(108, a))
        overlay.alpha_composite(grad, (0, 0))
    elif template == "poster_b":
        dr = ImageDraw.Draw(overlay)
        r = int(min(sw, sh) * 0.06)
        dr.rounded_rectangle(
            (sx, sy, sx + sw, sy + sh),
            radius=r,
            fill=(255, 255, 255, 188),
        )
    else:
        left_half = base_rgb.crop((0, 0, W // 2, H)).convert("L")
        lv = sum(left_half.getdata()) / max(left_half.size[0] * left_half.size[1], 1)
        dr = ImageDraw.Draw(overlay)
        r = int(min(sw, sh) * 0.05)
        if lv >= 130:
            dr.rounded_rectangle(
                (sx, sy, sx + sw, sy + sh),
                radius=r,
                fill=(255, 255, 255, 155),
            )
        else:
            dr.rounded_rectangle(
                (sx, sy, sx + sw, sy + sh),
                radius=r,
                fill=(0, 0, 0, 115),
            )


def draw_cta_button(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    center_xy: tuple[int, int],
    template: str,
    region_light: bool,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = max(18, int(tw * 0.12)), max(10, int(th * 0.35))
    r_btn = max(18, min(28, int((tw + pad_x * 2) * 0.08)))
    cx, cy = center_xy
    x0 = cx - (tw + 2 * pad_x) // 2
    y0 = cy - (th + 2 * pad_y) // 2
    x1 = x0 + tw + 2 * pad_x
    y1 = y0 + th + 2 * pad_y

    if template == "poster_a":
        fill_btn = (22, 32, 62, 235)
        txt_col = (255, 255, 255, 255)
    elif template == "poster_b":
        fill_btn = (255, 255, 255, 200)
        txt_col = (28, 28, 28, 255)
    else:
        if region_light:
            fill_btn = (28, 28, 62, 230)
            txt_col = (255, 255, 255, 255)
        else:
            fill_btn = (255, 255, 255, 72)
            outline_btn = (255, 255, 255, 230)
            bw = max(2, min(4, int(r_btn * 0.22)))
            draw.rounded_rectangle(
                (x0, y0, x1, y1), radius=r_btn, fill=fill_btn, outline=outline_btn, width=bw
            )
            tx = x0 + pad_x - bbox[0]
            ty = y0 + pad_y - bbox[1]
            draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
            return

    draw.rounded_rectangle((x0, y0, x1, y1), radius=r_btn, fill=fill_btn)
    tx = x0 + pad_x - bbox[0]
    ty = y0 + pad_y - bbox[1]
    draw.text((tx, ty), text, font=font, fill=txt_col)


def paste_logo_smart(
    overlay: Image.Image,
    logo_path: Path | None,
    safe: tuple[int, int, int, int],
    W: int,
    H: int,
    base_rgb: Image.Image,
) -> None:
    if not logo_path or not logo_path.is_file():
        return
    try:
        sx, sy, sw, sh = safe
        lg = Image.open(logo_path).convert("RGBA")
        lw_max = int(W * 0.10)
        aspect = lg.height / max(lg.width, 1)
        lw = min(lw_max, sw // 3)
        lh = int(lw * aspect)
        lg = lg.resize((lw, lh), Image.Resampling.LANCZOS)
        lx = sx + int(sw * 0.04)
        ly = sy + int(sh * 0.04)
        region = base_rgb.crop((lx, ly, lx + lw + 8, ly + lh + 8)).convert("L")
        lv = sum(region.getdata()) / max(region.size[0] * region.size[1], 1)
        logo_gray = lg.convert("L")
        lg_brightness = sum(logo_gray.getdata()) / max(logo_gray.size[0] * logo_gray.size[1], 1)
        need_plate = abs(lg_brightness - lv) < 35
        if need_plate:
            plate = Image.new("RGBA", (lw + 16, lh + 16), (0, 0, 0, 0))
            pd = ImageDraw.Draw(plate)
            pd.rounded_rectangle(
                (0, 0, lw + 15, lh + 15),
                radius=10,
                fill=(255, 255, 255, 170),
            )
            plate.alpha_composite(lg, (8, 8))
            overlay.paste(plate, (lx - 8, ly - 8), plate)
        else:
            overlay.paste(lg, (lx, ly), lg)
    except Exception as e:
        log.warning("Logo paste skipped: %s", e)


def _overlay_poster(
    base: Path,
    out: Path,
    *,
    template: str,
    copy_block: CopyBlock,
    logo_path: Path | None,
    settings: Settings,
) -> None:
    im = Image.open(base).convert("RGBA")
    W, H = im.size
    base_rgb = im.convert("RGB")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    if settings.assembler_skip_text_overlay:
        log.info("assembler: skip text overlay; logo only")
        paste_logo_smart(overlay, logo_path, get_text_safe_area(template, (W, H)), W, H, base_rgb)
        composed = Image.alpha_composite(im, overlay)
        out.parent.mkdir(parents=True, exist_ok=True)
        composed.convert("RGB").save(out, format="PNG")
        return

    safe = get_text_safe_area(template, (W, H))
    sx, sy, sw, sh = safe
    pad = int(min(sw, sh) * 0.06)
    ix, iy = sx + pad, sy + pad
    iw, ih = sw - 2 * pad, sh - 2 * pad

    draw_text_backplate(overlay, template, safe, W, H, base_rgb)
    paste_logo_smart(overlay, logo_path, safe, W, H, base_rgb)

    region_bbox = (ix, iy, ix + iw, iy + ih)
    text_rgb = choose_text_color(base_rgb, region_bbox)
    text_rgba = (*text_rgb, 255)

    region_light = estimate_region_brightness(base_rgb, region_bbox) >= 130

    ft, fb, fc, tag_lines, body_lines = fit_font_sizes(
        copy_block.tagline, copy_block.body, settings, iw, ih, template, H
    )

    lh_t = int(getattr(ft, "size", 20) * 1.22)
    lh_b = int(getattr(fb, "size", 16) * 1.25)
    gap = int(H * 0.012)

    y = iy + int(ih * 0.03)
    if logo_path and logo_path.is_file():
        logo_h_reserve = int(min(H, W) * 0.12)
        y = max(y, iy + logo_h_reserve)

    draw2 = ImageDraw.Draw(overlay)
    for line in tag_lines:
        draw2.text((ix, y), line, font=ft, fill=text_rgba)
        y += lh_t
    y += gap
    for line in body_lines:
        draw2.text((ix, y), line, font=fb, fill=text_rgba)
        y += lh_b

    cta_y_center = sy + sh - int(sh * 0.12)
    draw_cta_button(
        draw2,
        copy_block.cta,
        fc,
        (ix + iw // 2, cta_y_center),
        template,
        region_light,
    )

    composed = Image.alpha_composite(im, overlay)
    out.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out, format="PNG")


def render_layout_preview(
    image_path: Path,
    template: str,
    copy_block: CopyBlock,
    output_path: Path,
    *,
    logo_path: Path | None = None,
    settings: Settings | None = None,
) -> Path:
    """Do not call OpenAI. This is only for local text-overlay layout debugging; see scripts/test_layout.py."""
    if template not in _SAFE:
        raise ValueError(f"unknown template: {template}")
    settings = settings or get_settings()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _overlay_poster(
        image_path,
        output_path,
        template=template,
        copy_block=copy_block,
        logo_path=logo_path,
        settings=settings,
    )
    return output_path


def _resize_export(src: Path, out: Path, size: tuple[int, int]) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.thumbnail(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, (0, 0, 0))
        iw, ih = im.size
        cx = (size[0] - iw) // 2
        cy = (size[1] - ih) // 2
        canvas.paste(im, (cx, cy))
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out, format="PNG")


def _pil_text_clip(
    text: str,
    size: tuple[int, int],
    settings: Settings,
    duration: float,
    tmp_path: Path,
) -> ImageClip:
    w, h = size
    img = Image.new("RGBA", (w, h // 6), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_font_at_size(max(22, h // 40), settings)
    lines = wrap_text(draw, text, font, w - 40, max_lines=3)
    joined = "\n".join(lines)
    draw.multiline_text((20, 10), joined, font=font, fill=(255, 255, 255, 235), spacing=4)
    tmp_size = size[0], img.height
    img = img.resize(tmp_size, Image.Resampling.LANCZOS)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(tmp_path, format="PNG")
    clip = ImageClip(str(tmp_path))
    clip = _mp_with_duration(clip, duration)
    clip = _mp_with_position(clip, ("center", h * 0.72))
    return clip


def assemble_outputs(
    *,
    output_dir: Path,
    plan: GenerationPlan,
    image_paths: dict[str, Path],
    raw_video_path: Path | None,
    voiceover_path: Path | None,
    logo_path: Path | None,
    settings: Settings | None = None,
    final_suffix: str = "_final",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    settings = settings or get_settings()
    copy_use = plan.copies.professional

    def p(msg: str) -> None:
        if progress:
            progress(msg)

    p("assemble:posters")
    poster_a_out = output_dir / f"poster_a{final_suffix}.png"
    poster_b_out = output_dir / f"poster_b{final_suffix}.png"
    banner_out = output_dir / f"banner{final_suffix}.png"
    lifestyle_out = output_dir / "lifestyle.png"

    _overlay_poster(
        image_paths["poster_a"],
        poster_a_out,
        template="poster_a",
        copy_block=copy_use,
        logo_path=logo_path,
        settings=settings,
    )
    _overlay_poster(
        image_paths["poster_b"],
        poster_b_out,
        template="poster_b",
        copy_block=plan.copies.emotional,
        logo_path=logo_path,
        settings=settings,
    )
    _overlay_poster(
        image_paths["banner"],
        banner_out,
        template="banner",
        copy_block=plan.copies.promotional,
        logo_path=logo_path,
        settings=settings,
    )

    Image.open(image_paths["lifestyle"]).convert("RGB").save(lifestyle_out)

    exports: dict[str, Path] = {
        "poster_a_final": poster_a_out,
        "poster_b_final": poster_b_out,
        "banner_final": banner_out,
        "lifestyle": lifestyle_out,
    }

    if settings.export_poster_9_16:
        p("assemble:export_9_16")
        p9 = output_dir / "poster_9_16.png"
        _resize_export(poster_a_out, p9, settings.export_size_poster_9_16)
        exports["poster_9_16"] = p9
    if settings.export_poster_1_1:
        p("assemble:export_1_1")
        p1 = output_dir / "poster_1_1.png"
        _resize_export(poster_a_out, p1, settings.export_size_poster_1_1)
        exports["poster_1_1"] = p1
    if settings.export_banner_16_9:
        p("assemble:export_banner_16_9")
        b16 = output_dir / "banner_16_9.png"
        _resize_export(banner_out, b16, settings.export_size_banner_16_9)
        exports["banner_16_9"] = b16

    if raw_video_path is None or not raw_video_path.is_file():
        log.info("assembler: video step skipped (no raw video path).")
        return exports

    p("assemble:video")
    video_out = output_dir / "ad_video.mp4"
    try:
        full = VideoFileClip(str(raw_video_path), audio=True)
    except Exception as e:
        raise AssetError(f"Cannot open raw video {raw_video_path}: {e}") from e

    raw_dur = float(full.duration)
    vo_dur = 0.0
    if voiceover_path and voiceover_path.is_file():
        vo_probe = None
        try:
            vo_probe = AudioFileClip(str(voiceover_path))
            vo_dur = float(vo_probe.duration)
        except Exception as e:
            log.warning("Voiceover duration probe skipped: %s", e)
        finally:
            if vo_probe is not None:
                try:
                    vo_probe.close()
                except Exception:
                    pass

    trim_pref = float(settings.video_trim_output_seconds)
    cap = float(settings.video_max_output_seconds)
    # The final video duration is fixed and independent of the voiceover. Overlong voiceover is already truncated in the pipeline; here the visuals are still trimmed according to cap/trim/raw.
    timeline_dur = min(cap, trim_pref, raw_dur)

    main_len = min(raw_dur, timeline_dur)
    main_body = subclip_compat(full, 0, main_len)
    freeze_dur = max(0.0, timeline_dur - float(main_body.duration))
    clip = _freeze_extend_clip(main_body, freeze_dur)
    # Do not close full here: subclips still depend on the same VideoFileClip reader. Closing too early can make reader=None.
    if freeze_dur > 0.05:
        log.info(
            "assembler: extended video by %.2fs freeze tail (raw=%.2fs, timeline=%.2fs, vo=%.2fs)",
            freeze_dur,
            raw_dur,
            timeline_dur,
            vo_dur,
        )

    layers = [clip]
    if logo_path and logo_path.is_file():
        try:
            lg = ImageClip(str(logo_path))
            lg = _mp_with_duration(lg, clip.duration)
            lg = lg.resize(height=max(40, int(clip.h * 0.08)))
            lg = _mp_with_position(lg, (clip.w - lg.w - 16, 16))
            layers.append(lg)
        except Exception as e:
            log.warning("Video logo overlay skipped: %s", e)

    try:
        if not settings.assembler_skip_text_overlay:
            sub = _pil_text_clip(
                f"{copy_use.tagline}\n{copy_use.cta}",
                size=(clip.w, clip.h),
                settings=settings,
                duration=clip.duration,
                tmp_path=output_dir / "intermediate" / "_subtitle_strip.png",
            )
            layers.append(sub)
    except Exception as e:
        log.warning("Subtitle overlay skipped: %s", e)

    final_video = _mp_strip_video_audio(CompositeVideoClip(layers))

    audio_layers = []
    timeline_dur = float(clip.duration)
    sora_underlay = _sora_audio_for_timeline(full, main_len, timeline_dur, _SORA_ORIGINAL_MIX_VOLUME)
    if sora_underlay is not None:
        audio_layers.append(sora_underlay)
    if voiceover_path and voiceover_path.is_file():
        try:
            vo = AudioFileClip(str(voiceover_path))
            vo = subclip_compat(vo, 0, min(vo.duration, clip.duration))
            audio_layers.append(vo)
        except Exception as e:
            log.warning("Voiceover attach failed: %s", e)
    if settings.enable_bgm and settings.bgm_audio_path:
        bgm_p = Path(settings.bgm_audio_path)
        if bgm_p.is_file():
            try:
                bgm = _mp_scale_volume(AudioFileClip(str(bgm_p)), settings.bgm_volume)
                bgm = subclip_compat(bgm, 0, min(bgm.duration, clip.duration))
                audio_layers.append(bgm)
            except Exception as e:
                log.warning("BGM attach failed: %s", e)

    if audio_layers:
        if len(audio_layers) == 1:
            final_audio = subclip_compat(audio_layers[0], 0, clip.duration)
        else:
            final_audio = _mp_composite_audio_duration(
                CompositeAudioClip(audio_layers), clip.duration
            )
        final_video = _mp_attach_video_audio(final_video, final_audio)

    write_kw: dict = {
        "codec": "libx264",
        "fps": settings.video_export_fps,
        "threads": 2,
        "preset": "medium",
        "logger": None,
    }
    if audio_layers:
        write_kw["audio_codec"] = "aac"
    else:
        write_kw["audio"] = False
    final_video.write_videofile(str(video_out), **write_kw)
    clip.close()
    final_video.close()
    try:
        full.close()
    except Exception:
        pass
    for a in audio_layers:
        try:
            a.close()
        except Exception:
            pass

    exports["ad_video"] = video_out
    log.info("assembler: completed video %s", video_out)
    return exports
