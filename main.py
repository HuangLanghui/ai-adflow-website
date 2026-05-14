from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from ai_adflow.config import get_settings
from ai_adflow.exceptions import AdFlowError
from ai_adflow.logging_utils import setup_logging
from ai_adflow.pipeline import run_adflow

app = FastAPI(title="AI-AdFlow", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    setup_logging(get_settings().log_level)


@app.post("/generate")
async def generate(
    product_name: str = Form(...),
    brand_name: str | None = Form(None),
    output_dir: str = Form(...),
    product_image: UploadFile | None = File(None),
    logo: UploadFile | None = File(None),
) -> JSONResponse:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="adflow_upload_"))

    product_path: Path | None = None
    logo_path: Path | None = None
    try:
        if product_image is not None and product_image.filename:
            dest = tmp / Path(product_image.filename).name
            with dest.open("wb") as fh:
                shutil.copyfileobj(product_image.file, fh)
            product_path = dest
        if logo is not None and logo.filename:
            ldest = tmp / Path(logo.filename).name
            with ldest.open("wb") as fh:
                shutil.copyfileobj(logo.file, fh)
            logo_path = ldest

        result = run_adflow(
            product_image_path=product_path,
            product_name=product_name,
            brand_name=brand_name,
            logo_path=logo_path,
            output_dir=out,
        )
        return JSONResponse(result)
    except AdFlowError as e:
        return JSONResponse(
            {"error": str(e), "details": e.details},
            status_code=400,
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
