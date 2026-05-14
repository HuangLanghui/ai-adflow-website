from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os
import uuid
import shutil
import subprocess
import sys
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
def home():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


@app.post("/api/generate")
async def generate_campaign(
    image: UploadFile = File(...),
    product_name: str = Form("Minimal Electric Kettle")
):
    campaign_id = str(uuid.uuid4())

    input_path = UPLOAD_DIR / f"{campaign_id}_input.png"
    output_path = OUTPUT_DIR / campaign_id
    output_path.mkdir(parents=True, exist_ok=True)

    with open(input_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    try:
        command = [
            sys.executable,
            "run_demo.py",
            "-i",
            str(input_path),
            "--output",
            str(output_path)
        ]

        result = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=240
        )

        if result.returncode != 0:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Project1 pipeline failed.",
                    "stdout": result.stdout,
                    "stderr": result.stderr
                }
            )

        files = os.listdir(output_path)

        def find_file(keyword, extensions=(".png", ".jpg", ".jpeg", ".mp4", ".json")):
            for file in files:
                lower = file.lower()
                if keyword in lower and lower.endswith(extensions):
                    return f"/outputs/{campaign_id}/{file}"
            return None

        response_data = {
            "campaign_id": campaign_id,
            "input_url": f"/uploads/{campaign_id}_input.png",
            "assets": {
                "banner": find_file("banner"),
                "poster_a": find_file("poster_a"),
                "poster_b": find_file("poster_b"),
                "lifestyle": find_file("lifestyle"),
                "ad_video": find_file("ad_video"),
                "raw_video": find_file("raw_video")
            },
            "files": [
                f"/outputs/{campaign_id}/{file}"
                for file in files
            ],
            "message": "Project1 pipeline generated successfully."
        }

        return JSONResponse(response_data)

    except subprocess.TimeoutExpired:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Generation timed out. The Project1 pipeline took too long to run."
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e)
            }
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)