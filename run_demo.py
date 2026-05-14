"""
Run the AI-AdFlow pipeline locally with one command.

Product image and logo input priority, from highest to lowest:
  1) Command line: -i / --product-image and -l / --logo
  2) Environment variables: ADFLOW_PRODUCT_IMAGE, ADFLOW_LOGO_PATH, or PRODUCT_IMAGE_PATH
  3) Debug only: --use-example-kettle uses the built-in example kettle image. This is not recommended for real products.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from ai_adflow.config import clear_settings_cache, get_settings
from ai_adflow.logging_utils import setup_logging
from ai_adflow.pipeline import run_adflow

log = logging.getLogger("run_demo")


def _ensure_example_kettle(path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (512, 512), (245, 245, 240))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((120, 160, 392, 360), radius=40, fill=(160, 82, 45))
    d.rectangle((230, 120, 282, 200), fill=(90, 90, 90))
    d.polygon([(256, 120), (296, 160), (216, 160)], fill=(70, 70, 70))
    im.save(path, format="PNG")


def _resolve_path(label: str, p: Path) -> Path:
    p = p.expanduser().resolve()
    if not p.is_file():
        print(f"[Error] {label} is not a valid file: {p}", file=sys.stderr)
        sys.exit(2)
    return p


def resolve_product_image(args: argparse.Namespace, root: Path) -> Path:
    if args.product_image is not None:
        return _resolve_path("Product image (-i/--product-image)", args.product_image)
    env_p = os.getenv("ADFLOW_PRODUCT_IMAGE") or os.getenv("PRODUCT_IMAGE_PATH")
    if env_p:
        return _resolve_path("Product image (environment variable ADFLOW_PRODUCT_IMAGE/PRODUCT_IMAGE_PATH)", Path(env_p))
    if args.use_example_kettle:
        p = root / "examples" / "kettle.png"
        _ensure_example_kettle(p)
        log.warning("Using the example kettle image (--use-example-kettle), not your real product image.")
        return p.resolve()
    print(
        "Please provide a real product image using one of these options:\n"
        "  python run_demo.py -i D:\\images\\product.png ...\n"
        "  or set ADFLOW_PRODUCT_IMAGE=D:\\images\\product.png\n"
        "  for debugging only, add --use-example-kettle to use the built-in example image.",
        file=sys.stderr,
    )
    sys.exit(2)


def resolve_logo(args: argparse.Namespace) -> Path | None:
    if args.logo is not None:
        return _resolve_path("Logo (-l/--logo)", args.logo)
    env_l = os.getenv("ADFLOW_LOGO_PATH") or os.getenv("LOGO_PATH")
    if env_l:
        return _resolve_path("Logo (environment variable ADFLOW_LOGO_PATH/LOGO_PATH)", Path(env_l))
    return None


def main() -> None:
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    clear_settings_cache()

    parser = argparse.ArgumentParser(
        description="AI-AdFlow local demo. Use -i to provide a real product image path.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "outputs" / "demo_run",
        help="Output directory",
    )
    parser.add_argument(
        "-i",
        "--product-image",
        type=Path,
        default=None,
        metavar="PATH",
        help="Product reference image. Strongly recommended. You may also use ADFLOW_PRODUCT_IMAGE.",
    )
    parser.add_argument(
        "-l",
        "--logo",
        type=Path,
        default=None,
        metavar="PATH",
        help="Brand logo image. Optional. You may also use ADFLOW_LOGO_PATH.",
    )
    parser.add_argument(
        "--use-example-kettle",
        action="store_true",
        help="Use the built-in example kettle when no product image is provided. Debug only.",
    )
    parser.add_argument("--product-name", default="Smart Temperature-Control Kettle", help="Product name")
    parser.add_argument("--brand", default="DemoBrand", help="Brand name")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level)

    product_path = resolve_product_image(args, root)
    logo_path = resolve_logo(args)

    log.info("Product image: %s", product_path)
    log.info("Logo: %s", logo_path or "(none)")
    log.info("Output directory: %s", args.output.resolve())

    args.output.mkdir(parents=True, exist_ok=True)
    result = run_adflow(
        product_image_path=product_path,
        product_name=args.product_name,
        brand_name=args.brand,
        logo_path=logo_path,
        output_dir=args.output,
    )
    print(result)


if __name__ == "__main__":
    main()
