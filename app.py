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
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
def home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "AI-AdFlow backend is running."
    }


def find_file(files, keyword, extensions):
    """
    Find the first generated file that contains a keyword.
    """
    for file in files:
        lower = file.lower()
        if keyword in lower and lower.endswith(extensions):
            return file
    return None


@app.post("/api/generate")
async def generate_campaign(
    image: UploadFile = File(...),
    product_name: str = Form("Minimal Electric Kettle")
):
    campaign_id = str(uuid.uuid4())

    input_path = UPLOAD_DIR / f"{campaign_id}_input.png"
    output_path = OUTPUT_DIR / campaign_id
    output_path.mkdir(parents=True, exist_ok=True)

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(image.file, f)

        run_demo_path = BASE_DIR / "run_demo.py"

        if not run_demo_path.exists():
            return JSONResponse(
                status_code=500,
                content={
                    "error": "run_demo.py was not found.",
                    "detail": f"Expected path: {str(run_demo_path)}"
                }
            )

        command = [
            sys.executable,
            str(run_demo_path),
            "-i",
            str(input_path),
            "--output",
            str(output_path)
        ]

        print("Running Project1 command:")
        print(" ".join(command))

        result = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=420
        )

        print("Project1 stdout:")
        print(result.stdout)

        print("Project1 stderr:")
        print(result.stderr)

        if result.returncode != 0:
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Project1 pipeline failed.",
                    "returncode": result.returncode,
                    "stdout": result.stdout[-3000:],
                    "stderr": result.stderr[-3000:]
                }
            )

        files = os.listdir(output_path)

        banner = find_file(files, "banner", (".png", ".jpg", ".jpeg"))
        poster_a = find_file(files, "poster_a", (".png", ".jpg", ".jpeg"))
        poster_b = find_file(files, "poster_b", (".png", ".jpg", ".jpeg"))
        lifestyle = find_file(files, "lifestyle", (".png", ".jpg", ".jpeg"))
        ad_video = find_file(files, "ad_video", (".mp4", ".mov", ".webm"))
        raw_video = find_file(files, "raw_video", (".mp4", ".mov", ".webm"))
        quality_report = find_file(files, "quality_report", (".json",))
        product_profile = find_file(files, "product_profile", (".json",))
        generation_plan = find_file(files, "generation_plan", (".json",))

        def output_url(file_name):
            if file_name:
                return f"/outputs/{campaign_id}/{file_name}"
            return None

        return JSONResponse({
            "message": "Project1 pipeline generated successfully.",
            "campaign_id": campaign_id,
            "input_url": f"/uploads/{campaign_id}_input.png",
            "assets": {
                "banner": output_url(banner),
                "poster_a": output_url(poster_a),
                "poster_b": output_url(poster_b),
                "lifestyle": output_url(lifestyle),
                "ad_video": output_url(ad_video),
                "raw_video": output_url(raw_video)
            },
            "reports": {
                "quality_report": output_url(quality_report),
                "product_profile": output_url(product_profile),
                "generation_plan": output_url(generation_plan)
            },
            "all_files": [
                f"/outputs/{campaign_id}/{file}"
                for file in files
            ]
        })

    except subprocess.TimeoutExpired:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Generation timed out.",
                "detail": "The Project1 pipeline took too long to run on the server."
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": "Unexpected server error.",
                "detail": str(e)
            }
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)