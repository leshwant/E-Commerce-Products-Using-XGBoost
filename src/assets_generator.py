"""Generate brand logo and category product thumbnails locally using Pillow."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import config


CATEGORY_FILE_MAP = {
    "Electronics": "electronics.png",
    "Fashion & Apparel": "fashion_apparel.png",
    "Home & Kitchen": "home_kitchen.png",
    "Beauty & Personal Care": "beauty_personal_care.png",
    "Sports & Fitness": "sports_fitness.png",
    "Accessories": "accessories.png",
}

CATEGORY_PALETTE = {
    "Electronics": ((11, 27, 56), (37, 99, 235), (56, 189, 248)),
    "Fashion & Apparel": ((15, 23, 42), (99, 102, 241), (165, 180, 252)),
    "Home & Kitchen": ((12, 30, 54), (14, 165, 233), (125, 211, 252)),
    "Beauty & Personal Care": ((17, 29, 53), (236, 72, 153), (249, 168, 212)),
    "Sports & Fitness": ((10, 28, 48), (16, 185, 129), (110, 231, 183)),
    "Accessories": ((15, 25, 48), (245, 158, 11), (253, 224, 71)),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def generate_logo(path: Path = config.LOGO_PATH, force: bool = False) -> Path:
    """Create the dark-navy and white PricePulse AI logo PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return path

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark navy squircle
    draw.rounded_rectangle([8, 8, size - 8, size - 8], radius=48, fill=(11, 21, 40, 255))
    draw.rounded_rectangle(
        [14, 14, size - 14, size - 14],
        radius=42,
        outline=(56, 189, 248, 140),
        width=3,
    )

    # Subtle analytics bars inside badge
    bars = [
        (56, 150, 82, 198, (37, 99, 235, 255)),
        (94, 122, 120, 198, (14, 165, 233, 255)),
        (132, 92, 158, 198, (56, 189, 248, 255)),
        (170, 66, 196, 198, (16, 185, 129, 255)),
    ]
    for x0, y0, x1, y1, color in bars:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=color)

    # Upward dynamic pricing pulse line
    points = [(48, 134), (92, 108), (134, 118), (196, 56)]
    draw.line(points, fill=(255, 255, 255, 245), width=7, joint="curve")
    for px, py in points:
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(255, 255, 255, 255))

    # Upward arrow head at peak
    draw.polygon([(198, 48), (176, 56), (190, 74)], fill=(255, 255, 255, 255))

    img.save(path, format="PNG")
    return path


def _draw_category_icon(draw: ImageDraw.ImageDraw, category: str, accent: tuple, highlight: tuple) -> None:
    cx, cy = 160, 102
    if category == "Electronics":
        # Stylized wireless headphones
        draw.arc([cx - 42, cy - 42, cx + 42, cy + 28], start=180, end=360, fill=highlight, width=9)
        draw.rounded_rectangle([cx - 52, cy - 4, cx - 28, cy + 36], radius=10, fill=accent, outline=(255, 255, 255), width=2)
        draw.rounded_rectangle([cx + 28, cy - 4, cx + 52, cy + 36], radius=10, fill=accent, outline=(255, 255, 255), width=2)
    elif category == "Fashion & Apparel":
        # Stylized t-shirt / jacket silhouette
        pts = [
            (cx - 26, cy - 38), (cx - 10, cy - 38), (cx, cy - 28), (cx + 10, cy - 38),
            (cx + 26, cy - 38), (cx + 54, cy - 16), (cx + 42, cy + 6), (cx + 28, cy - 4),
            (cx + 28, cy + 40), (cx - 28, cy + 40), (cx - 28, cy - 4), (cx - 42, cy + 6),
            (cx - 54, cy - 16),
        ]
        draw.polygon(pts, fill=accent, outline=(255, 255, 255))
        draw.line([(cx, cy - 28), (cx, cy + 40)], fill=highlight, width=2)
    elif category == "Home & Kitchen":
        # Stylized espresso/kettle appliance
        draw.rounded_rectangle([cx - 34, cy - 24, cx + 26, cy + 36], radius=10, fill=accent, outline=(255, 255, 255), width=2)
        draw.rounded_rectangle([cx - 24, cy - 36, cx + 16, cy - 22], radius=5, fill=highlight)
        draw.arc([cx + 16, cy - 14, cx + 48, cy + 22], start=270, end=90, fill=highlight, width=7)
        draw.rectangle([cx - 42, cy + 36, cx + 34, cy + 44], fill=(255, 255, 255))
    elif category == "Beauty & Personal Care":
        # Stylized luxury serum bottle
        draw.rounded_rectangle([cx - 24, cy - 12, cx + 24, cy + 42], radius=10, fill=accent, outline=(255, 255, 255), width=2)
        draw.rectangle([cx - 10, cy - 28, cx + 10, cy - 12], fill=highlight)
        draw.rounded_rectangle([cx - 14, cy - 42, cx + 14, cy - 28], radius=4, fill=(255, 255, 255))
        draw.rectangle([cx - 14, cy + 6, cx + 14, cy + 26], fill=(255, 255, 255, 200))
    elif category == "Sports & Fitness":
        # Stylized dumbbell
        draw.rectangle([cx - 34, cy - 5, cx + 34, cy + 5], fill=(255, 255, 255))
        draw.rounded_rectangle([cx - 50, cy - 26, cx - 32, cy + 26], radius=6, fill=accent, outline=highlight, width=2)
        draw.rounded_rectangle([cx + 32, cy - 26, cx + 50, cy + 26], radius=6, fill=accent, outline=highlight, width=2)
        draw.rounded_rectangle([cx - 60, cy - 18, cx - 48, cy + 18], radius=5, fill=highlight)
        draw.rounded_rectangle([cx + 48, cy - 18, cx + 60, cy + 18], radius=5, fill=highlight)
    else:
        # Stylized smartwatch / accessory
        draw.rounded_rectangle([cx - 14, cy - 46, cx + 14, cy + 46], radius=6, fill=accent)
        draw.rounded_rectangle([cx - 26, cy - 26, cx + 26, cy + 26], radius=12, fill=(15, 23, 42), outline=(255, 255, 255), width=3)
        draw.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], outline=highlight, width=2)
        draw.line([(cx, cy), (cx, cy - 9)], fill=(255, 255, 255), width=2)
        draw.line([(cx, cy), (cx + 8, cy + 4)], fill=highlight, width=2)


def generate_category_thumbnails(force: bool = False) -> dict[str, Path]:
    """Generate clean PNG thumbnails for all product categories."""
    config.PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    font_small = _load_font(15, bold=True)

    for category, filename in CATEGORY_FILE_MAP.items():
        out_path = config.PRODUCT_IMAGES_DIR / filename
        paths[category] = out_path
        if out_path.exists() and not force:
            continue

        bg, accent, highlight = CATEGORY_PALETTE[category]
        img = Image.new("RGB", (320, 220), bg)
        draw = ImageDraw.Draw(img)

        # Subtle background concentric studio glow
        draw.ellipse([70, 15, 250, 195], fill=(bg[0] + 12, bg[1] + 18, bg[2] + 32))
        draw.ellipse([98, 43, 222, 167], fill=(bg[0] + 20, bg[1] + 28, bg[2] + 46))

        _draw_category_icon(draw, category, accent, highlight)

        # Category label pill at bottom
        draw.rounded_rectangle([24, 174, 296, 204], radius=12, fill=(255, 255, 255))
        bbox = draw.textbbox((0, 0), category.upper(), font=font_small)
        tw = bbox[2] - bbox[0]
        draw.text(((320 - tw) / 2, 180), category.upper(), fill=(11, 21, 40), font=font_small)

        img.save(out_path, format="PNG")
    return paths


def get_product_image_path(category: str, custom_path: str | None = None) -> str:
    """Resolve an existing product thumbnail path for display."""
    if custom_path and Path(custom_path).exists():
        return str(custom_path)
    filename = CATEGORY_FILE_MAP.get(category, "accessories.png")
    candidate = config.PRODUCT_IMAGES_DIR / filename
    if not candidate.exists():
        generate_category_thumbnails()
    return str(candidate)


def ensure_assets() -> None:
    """Ensure logo and product thumbnails exist on disk."""
    generate_logo()
    generate_category_thumbnails()
