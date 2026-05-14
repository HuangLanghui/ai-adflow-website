from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
import os
import uuid
import numpy as np

app = FastAPI()

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


@app.get("/")
def home():
    return FileResponse("static/index.html")


def get_dominant_color(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((80, 80))
    pixels = np.array(img).reshape(-1, 3)
    avg = pixels.mean(axis=0).astype(int)
    hex_color = "#{:02x}{:02x}{:02x}".format(avg[0], avg[1], avg[2])
    return hex_color, tuple(avg)


def create_mock_asset(input_path, output_path, title, subtitle, style_type):
    product = Image.open(input_path).convert("RGBA")

    if style_type == "banner":
        canvas = Image.new("RGB", (1600, 900), (245, 245, 245))
        product.thumbnail((520, 520))
        product_x = 950
        product_y = 210
        text_x = 120
        text_y = 260
        text_color = (20, 20, 20)

    elif style_type == "poster_b":
        canvas = Image.new("RGB", (1200, 1600), (248, 232, 210))
        product.thumbnail((700, 700))
        product_x = (1200 - product.width) // 2
        product_y = 570
        text_x = 80
        text_y = 130
        text_color = (80, 50, 30)

    else:
        canvas = Image.new("RGB", (1200, 1600), (230, 232, 235))
        product.thumbnail((700, 700))
        product_x = (1200 - product.width) // 2
        product_y = 570
        text_x = 80
        text_y = 130
        text_color = (20, 20, 20)

    canvas.paste(product, (product_x, product_y), product)
    draw = ImageDraw.Draw(canvas)

    try:
        title_font = ImageFont.truetype("arial.ttf", 72)
        subtitle_font = ImageFont.truetype("arial.ttf", 38)
    except:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()

    draw.text((text_x, text_y), title, fill=text_color, font=title_font)
    draw.text((text_x, text_y + 100), subtitle, fill=text_color, font=subtitle_font)

    canvas.save(output_path)


@app.post("/api/generate")
async def generate_campaign(
    image: UploadFile = File(...),
    product_name: str = Form("Minimal Electric Kettle")
):
    campaign_id = str(uuid.uuid4())

    input_path = os.path.join(UPLOAD_DIR, f"{campaign_id}_input.png")

    with open(input_path, "wb") as f:
        f.write(await image.read())

    hex_color, rgb_color = get_dominant_color(input_path)

    analysis = {
        "dominant_color": hex_color,
        "material": "smooth metal / matte plastic",
        "visual_style": "minimalist, premium, clean, modern",
        "lighting": "soft studio lighting",
        "brand_keywords": [
            "minimal",
            "premium",
            "calm",
            "clean",
            "modern lifestyle"
        ]
    }

    copywriting = {
        "professional": {
            "tagline": "Designed for Quiet Precision.",
            "body": f"{product_name} brings minimalist engineering and everyday performance into one refined object.",
            "cta": "Discover the Collection"
        },
        "emotional": {
            "tagline": "A Warmer Start to Every Morning.",
            "body": f"Turn small daily rituals into calm, beautiful moments with {product_name}.",
            "cta": "Make Home Feel Softer"
        },
        "promotional": {
            "tagline": "Upgrade Your Everyday Routine.",
            "body": f"Experience premium design and effortless usability with {product_name}.",
            "cta": "Shop Now"
        }
    }

    poster_a_path = os.path.join(OUTPUT_DIR, f"{campaign_id}_poster_a.png")
    poster_b_path = os.path.join(OUTPUT_DIR, f"{campaign_id}_poster_b.png")
    banner_path = os.path.join(OUTPUT_DIR, f"{campaign_id}_banner.png")
    lifestyle_path = os.path.join(OUTPUT_DIR, f"{campaign_id}_lifestyle.png")

    create_mock_asset(
        input_path,
        poster_a_path,
        "PURE FORM",
        "Minimal design for modern living.",
        "poster_a"
    )

    create_mock_asset(
        input_path,
        poster_b_path,
        "MORNING, REFINED",
        "A softer ritual for everyday life.",
        "poster_b"
    )

    create_mock_asset(
        input_path,
        banner_path,
        "AI-AdFlow Campaign",
        "Automated visual system for brand consistency.",
        "banner"
    )

    create_mock_asset(
        input_path,
        lifestyle_path,
        "LIFESTYLE IMAGE",
        "Generated scene preview.",
        "poster_b"
    )

    return JSONResponse({
        "input_url": f"/uploads/{campaign_id}_input.png",
        "analysis": analysis,
        "copywriting": copywriting,
        "assets": {
            "poster_a": f"/outputs/{campaign_id}_poster_a.png",
            "poster_b": f"/outputs/{campaign_id}_poster_b.png",
            "banner": f"/outputs/{campaign_id}_banner.png",
            "lifestyle": f"/outputs/{campaign_id}_lifestyle.png"
        },
        "video": {
            "status": "Prototype placeholder",
            "description": "15s video generation module will be connected in the next stage."
        },
        "audio": {
            "status": "Prototype placeholder",
            "description": "15s AI background music module will be connected in the next stage."
        }
    })


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
uvicorn.run(app, host="0.0.0.0", port=port)