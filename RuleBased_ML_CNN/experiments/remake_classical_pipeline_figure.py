"""Rebuild the classical pipeline figure with cleaner alignment and typography.

This keeps the same semantic content and stage thumbnails while improving layout
for manuscript readability.

Run:
  python -m experiments.remake_classical_pipeline_figure
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = PROJECT_ROOT / "latex" / "Figures"
SRC_PATH = FIG_DIR / "classical_thermal_image_processing.png"
OUT_PATH = FIG_DIR / "classical_thermal_image_processing.png"

# Stage thumbnail crop windows from the current figure (x0, y0, x1, y1).
# These preserve the exact visual examples while the outer layout is rebuilt.
THUMB_CROPS = {
    1: (27, 114, 211, 329),
    2: (268, 114, 453, 329),
    3: (510, 114, 694, 329),
    4: (768, 114, 953, 329),
    5: (1010, 114, 1194, 329),
    6: (1252, 114, 1437, 329),
    7: (1494, 114, 1678, 329),
    8: (1427, 607, 1618, 793),
    9: (699, 659, 1008, 819),
}

PALETTE = {
    1: (33, 92, 182),
    2: (56, 145, 72),
    3: (243, 114, 24),
    4: (121, 77, 162),
    5: (240, 180, 24),
    6: (25, 148, 166),
    7: (33, 92, 182),
    8: (230, 72, 120),
    9: (33, 92, 182),
}

STAGES = {
    1: {
        "title": "RAW INPUT\nFRAME",
        "bullets": [
            "Raw thermal sensor frame",
            "Pixel-wise temperature map",
        ],
    },
    2: {
        "title": "PREPROCESSING",
        "bullets": [
            "Temporal signal smoothing",
            "Spatial noise suppression",
        ],
    },
    3: {
        "title": "BACKGROUND\nMODELING",
        "bullets": [
            "Bootstrap-time foreground repair",
            "Cool-biased background initialization",
        ],
    },
    4: {
        "title": "BACKGROUND\nSUBTRACTION",
        "bullets": [
            "Frame-to-background differencing",
            "Foreground response enhancement",
        ],
    },
    5: {
        "title": "THRESHOLDING",
        "bullets": [
            "Adaptive background-relative thresholding",
            "Ambient-relative foreground validation",
        ],
    },
    6: {
        "title": "BLOB DETECTION",
        "bullets": [
            "Connected-component extraction",
            "Geometric and thermal feature extraction",
        ],
    },
    7: {
        "title": "TRACKING",
        "bullets": [
            "Blob-to-track association",
            "Multi-target temporal tracking",
        ],
    },
    8: {
        "title": "HUMAN DETECTION",
        "bullets": [
            "Motion-aware target classification",
            "Temperature-aware human validation",
        ],
    },
    9: {
        "title": "BACKGROUND UPDATE",
        "bullets": [
            "Conservative online adaptation",
            "Slow background model update",
        ],
    },
}

try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS  # Pillow >= 9
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS  # Older Pillow


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for name in names:
        path = Path(name)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, width: int) -> str:
    words = text.split()
    lines = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if draw.textlength(trial, font=font) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


def _draw_rounded(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], color: Tuple[int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=22, outline=color, width=2, fill=(255, 255, 255))


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: Tuple[int, int],
    end: Tuple[int, int],
    width: int = 3,
    dashed: bool = False,
    color: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    if dashed:
        dash = 14
        gap = 10
        x0, y0 = start
        x1, y1 = end
        if x0 == x1:
            step = dash + gap
            y = min(y0, y1)
            y_end = max(y0, y1)
            while y < y_end:
                y2 = min(y + dash, y_end)
                draw.line((x0, y, x1, y2), fill=color, width=width)
                y += step
        elif y0 == y1:
            step = dash + gap
            x = min(x0, x1)
            x_end = max(x0, x1)
            while x < x_end:
                x2 = min(x + dash, x_end)
                draw.line((x, y0, x2, y1), fill=color, width=width)
                x += step
        else:
            draw.line((x0, y0, x1, y1), fill=color, width=width)
    else:
        draw.line((start[0], start[1], end[0], end[1]), fill=color, width=width)

    # Arrow head for horizontal or vertical arrows.
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) >= abs(y1 - y0):
        sign = 1 if x1 > x0 else -1
        p1 = (x1, y1)
        p2 = (x1 - sign * 16, y1 - 8)
        p3 = (x1 - sign * 16, y1 + 8)
    else:
        sign = 1 if y1 > y0 else -1
        p1 = (x1, y1)
        p2 = (x1 - 8, y1 - sign * 16)
        p3 = (x1 + 8, y1 - sign * 16)
    draw.polygon((p1, p2, p3), fill=color)


def _paste_thumb(
    canvas: Image.Image,
    src: Image.Image,
    crop_box: Tuple[int, int, int, int],
    target_box: Tuple[int, int, int, int],
) -> None:
    thumb = src.crop(crop_box)
    thumb = thumb.resize((target_box[2] - target_box[0], target_box[3] - target_box[1]), RESAMPLE_LANCZOS)
    # Very light cleanup for readability without changing content.
    thumb = ImageEnhance.Contrast(thumb).enhance(1.06)
    thumb = thumb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=110, threshold=3))
    canvas.paste(thumb, target_box)


def _stage_box(
    draw: ImageDraw.ImageDraw,
    canvas: Image.Image,
    src: Image.Image,
    idx: int,
    box: Tuple[int, int, int, int],
    title_font: ImageFont.ImageFont,
    bullet_font: ImageFont.ImageFont,
    number_font: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = box
    color = PALETTE[idx]
    _draw_rounded(draw, box, color)

    # Number badge.
    badge_r = 22
    cx, cy = x0 + 40, y0 + 42
    draw.ellipse((cx - badge_r, cy - badge_r, cx + badge_r, cy + badge_r), fill=color)
    num_txt = str(idx)
    tw = draw.textlength(num_txt, font=number_font)
    draw.text((cx - tw / 2, cy - 16), num_txt, fill=(255, 255, 255), font=number_font)

    # Title.
    title = STAGES[idx]["title"]
    draw.multiline_text((x0 + 72, y0 + 16), title, fill=color, font=title_font, spacing=2)

    # Thumbnail.
    thumb_margin = 18
    thumb_top = y0 + 104
    thumb_h = 218 if idx in (8, 9) else 300
    thumb_box = (x0 + thumb_margin, thumb_top, x1 - thumb_margin, thumb_top + thumb_h)
    _paste_thumb(canvas, src, THUMB_CROPS[idx], thumb_box)

    # Bullet list.
    text_y = thumb_box[3] + 18
    bullet_w = (x1 - x0) - 40
    for bullet in STAGES[idx]["bullets"]:
        wrapped = _wrap(draw, bullet, bullet_font, bullet_w - 20)
        lines = wrapped.split("\n")
        draw.text((x0 + 18, text_y), "•", fill=(18, 18, 18), font=bullet_font)
        draw.multiline_text((x0 + 42, text_y), wrapped, fill=(18, 18, 18), font=bullet_font, spacing=4)
        text_y += max(34, 28 * len(lines) + 8)


def build() -> None:
    src = Image.open(SRC_PATH).convert("RGB")

    width, height = 2400, 1450
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(48, bold=True)
    stage_title_font = _load_font(44, bold=True)
    bullet_font = _load_font(39, bold=False)
    number_font = _load_font(32, bold=True)
    legend_font = _load_font(40, bold=False)

    # Layout.
    margin_x = 20
    panel_w = 317
    panel_h = 760
    gap = 20
    top_y = 28

    top_boxes = {}
    for i in range(1, 8):
        x0 = margin_x + (i - 1) * (panel_w + gap)
        box = (x0, top_y, x0 + panel_w, top_y + panel_h)
        top_boxes[i] = box

    box8 = (width - margin_x - panel_w, 920, width - margin_x, 1415)
    box9 = (865, 920, 1535, 1415)

    # Build stage panels.
    for i in range(1, 8):
        _stage_box(draw, canvas, src, i, top_boxes[i], stage_title_font, bullet_font, number_font)
    _stage_box(draw, canvas, src, 8, box8, stage_title_font, bullet_font, number_font)
    _stage_box(draw, canvas, src, 9, box9, stage_title_font, bullet_font, number_font)

    # Main arrows 1->...->7.
    for i in range(1, 7):
        b0 = top_boxes[i]
        b1 = top_boxes[i + 1]
        _arrow(draw, (b0[2], (b0[1] + b0[3]) // 2), (b1[0] - 2, (b1[1] + b1[3]) // 2), width=4)

    # 7 -> 8 vertical arrow.
    b7 = top_boxes[7]
    _arrow(draw, ((b7[0] + b7[2]) // 2, b7[3]), ((b7[0] + b7[2]) // 2, box8[1] - 10), width=4)

    # Dashed feedback 8 -> 9 -> 3.
    y_line = 1145
    _arrow(draw, (box8[0], y_line), (box9[2] + 8, y_line), width=3, dashed=True)
    _arrow(draw, (box9[0], y_line), (top_boxes[3][0] + panel_w // 2, y_line), width=3, dashed=True)
    _arrow(draw, (top_boxes[3][0] + panel_w // 2, y_line), (top_boxes[3][0] + panel_w // 2, top_boxes[3][3]), width=3, dashed=True)

    # Legend block.
    legend = (24, 1012, 420, 1330)
    draw.rounded_rectangle(legend, radius=16, outline=(155, 155, 155), width=2, fill=(255, 255, 255))
    _arrow(draw, (48, 1068), (126, 1068), width=4)
    draw.text((150, 1046), "Main processing flow", fill=(18, 18, 18), font=legend_font)
    _arrow(draw, (48, 1140), (126, 1140), width=3, dashed=True)
    draw.text((150, 1117), "Background update feedback", fill=(18, 18, 18), font=legend_font)

    legend_num_font = _load_font(36, bold=True)
    draw.ellipse((48, 1210, 86, 1248), fill=PALETTE[1])
    draw.text((60, 1214), "1", fill=(255, 255, 255), font=legend_num_font)
    draw.text((98, 1213), "-", fill=(18, 18, 18), font=legend_font)
    draw.ellipse((122, 1210, 160, 1248), fill=PALETTE[7])
    draw.text((134, 1214), "8", fill=(255, 255, 255), font=legend_num_font)
    draw.text((170, 1214), "Processing stages", fill=(18, 18, 18), font=legend_font)

    draw.ellipse((64, 1280, 102, 1318), fill=PALETTE[9])
    draw.text((76, 1284), "9", fill=(255, 255, 255), font=legend_num_font)
    draw.text((120, 1283), "Background update stage", fill=(18, 18, 18), font=legend_font)

    # Optional top title for standalone readability (content unchanged).
    draw.text(
        (width // 2 - draw.textlength("CLASSICAL THERMAL COUNTING PIPELINE", font=title_font) // 2, 2),
        "CLASSICAL THERMAL COUNTING PIPELINE",
        fill=(30, 30, 30),
        font=title_font,
    )

    canvas.save(OUT_PATH, format="PNG", optimize=True)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    build()
