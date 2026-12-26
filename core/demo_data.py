"""Sample demo data and synthetic CCTV preview frames for instant presentations."""

from io import BytesIO
from typing import Any, Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz import fuzz


def compute_plate_similarity(plate_a: str, plate_b: str) -> float:
    """Return normalized Levenshtein similarity score (0 to 100)."""
    clean_a = plate_a.upper().replace(" ", "").replace("?", "")
    clean_b = plate_b.upper().replace(" ", "").replace("?", "")
    if not clean_a or not clean_b:
        return 0.0
    return round(fuzz.ratio(clean_a, clean_b), 1)


def compute_fusion_score(
    plate_sim: float,
    color_sim: float,
    plate_weight: float,
    color_weight: float,
) -> float:
    """Weighted fusion score mimicking the synopsis's multi-modal matching."""
    total_w = plate_weight + color_weight
    if total_w <= 0:
        return 0.0
    return round((plate_sim * plate_weight + color_sim * color_weight) / total_w, 1)


def _get_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_car(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    body_color: Tuple[int, int, int],
    plate_text: str,
    highlight: bool = False,
) -> None:
    """Draw a simple stylized car silhouette for the synthetic CCTV preview."""
    # Shadow
    draw.rounded_rectangle([x + 4, y + h - 8, x + w + 4, y + h + 4], radius=6, fill=(20, 24, 30))
    # Lower body
    draw.rounded_rectangle([x, y + h // 3, x + w, y + h], radius=10, fill=body_color)
    # Cabin / roof
    roof_margin = w // 6
    draw.polygon(
        [
            (x + roof_margin, y + h // 3 + 4),
            (x + roof_margin + 18, y),
            (x + w - roof_margin - 18, y),
            (x + w - roof_margin, y + h // 3 + 4),
        ],
        fill=body_color,
    )
    # Windshield
    draw.polygon(
        [
            (x + roof_margin + 12, y + h // 3),
            (x + roof_margin + 24, y + 6),
            (x + w - roof_margin - 24, y + 6),
            (x + w - roof_margin - 12, y + h // 3),
        ],
        fill=(110, 145, 175),
    )
    # Headlights
    draw.rounded_rectangle([x + 8, y + h // 2 + 2, x + 28, y + h // 2 + 12], radius=3, fill=(255, 244, 180))
    draw.rounded_rectangle([x + w - 28, y + h // 2 + 2, x + w - 8, y + h // 2 + 12], radius=3, fill=(255, 244, 180))
    # License plate
    pw, ph = max(56, w // 2), 18
    px = x + (w - pw) // 2
    py = y + h - 24
    draw.rectangle([px, py, px + pw, py + ph], fill=(242, 242, 240), outline=(40, 40, 40), width=1)
    draw.text((px + 5, py + 3), plate_text, fill=(20, 20, 20), font=_get_font(11))
    # Wheels
    draw.ellipse([x + 12, y + h - 14, x + 36, y + h + 8], fill=(25, 28, 32))
    draw.ellipse([x + w - 36, y + h - 14, x + w - 12, y + h + 8], fill=(25, 28, 32))

    # Tracking box
    if highlight:
        draw.rectangle([x - 6, y - 6, x + w + 6, y + h + 10], outline=(34, 197, 94), width=3)


def make_cctv_frame(
    cam_name: str,
    timestamp: str,
    plate_label: str,
    match_label: str,
    target_color: Tuple[int, int, int],
    target_pos: Tuple[int, int],
    extra_car: Tuple[int, int, Tuple[int, int, int], str],
    seed_offset: int = 0,
) -> bytes:
    """Create a synthetic CCTV-style preview image as PNG bytes."""
    width, height = 640, 360
    img = Image.new("RGB", (width, height), (34, 39, 48))
    draw = ImageDraw.Draw(img)

    # Sky / horizon & buildings
    draw.rectangle([0, 0, width, 125], fill=(26, 32, 44))
    for i in range(0, width, 64):
        bh = 45 + ((i * 7 + seed_offset * 19) % 45)
        draw.rectangle([i + 2, 125 - bh, i + 54, 125], fill=(38, 45, 58))

    # Road surface
    draw.rectangle([0, 125, width, height], fill=(56, 61, 69))
    # Sidewalk / curbs
    draw.rectangle([0, 125, width, 140], fill=(82, 88, 96))
    # Lane dashes
    for lx in range(20, width, 80):
        draw.rectangle([lx, 240, lx + 42, 246], fill=(215, 210, 175))

    # Background / non-matched car
    ex, ey, ec, ep = extra_car
    _draw_car(draw, ex, ey, 118, 72, ec, ep, highlight=False)

    # Matched target car (green bounding box)
    tx, ty = target_pos
    _draw_car(draw, tx, ty, 152, 92, target_color, plate_label, highlight=True)

    # Label tag above bounding box
    tag_font = _get_font(13)
    tag_text = f"ID #V-104 | {match_label}"
    draw.rectangle([tx - 6, ty - 28, tx + 218, ty - 6], fill=(22, 163, 74))
    draw.text((tx, ty - 24), tag_text, fill=(255, 255, 255), font=tag_font)

    # Top CCTV HUD bar
    draw.rectangle([0, 0, width, 34], fill=(12, 16, 23))
    hud_font = _get_font(14)
    draw.ellipse([12, 11, 22, 21], fill=(239, 68, 68))
    draw.text((30, 9), f"{cam_name}  •  REC", fill=(235, 240, 248), font=hud_font)
    draw.text((width - 170, 9), timestamp, fill=(148, 163, 184), font=hud_font)

    # Subtle bottom OCR note
    draw.rectangle([0, height - 28, width, height], fill=(12, 16, 23))
    draw.text(
        (12, height - 22),
        f"Demo Preview  |  OCR Read: {plate_label}",
        fill=(148, 163, 184),
        font=_get_font(12),
    )

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_crop_image(
    body_color: Tuple[int, int, int],
    plate_text: str,
    caption: str,
) -> bytes:
    """Create a zoomed vehicle crop thumbnail for the match comparison card."""
    width, height = 260, 150
    img = Image.new("RGB", (width, height), (30, 36, 46))
    draw = ImageDraw.Draw(img)
    _draw_car(draw, 54, 24, 152, 92, body_color, plate_text, highlight=True)
    draw.text((12, height - 22), caption, fill=(203, 213, 225), font=_get_font(12))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_demo_scenario(
    plate_weight: float = 0.6,
    color_weight: float = 0.4,
    distance_m: int = 420,
) -> Dict[str, Any]:
    """Return a realistic cross-camera tracking demo scenario."""
    candidates_raw: List[Dict[str, Any]] = [
        {
            "vehicle_id": "V-104",
            "cam1_plate": "KA01MJ4821",
            "cam2_plate": "KA01M?482?",
            "cam1_time": "10:14:22",
            "cam2_time": "10:15:00",
            "travel_sec": 38,
            "color_name": "Crimson Red",
            "color_sim": 91.4,
            "rgb": (190, 48, 56),
            "note": "Matched despite partial blur on Cam 2 plate",
        },
        {
            "vehicle_id": "V-109",
            "cam1_plate": "KA01MJ4821",
            "cam2_plate": "KA05AB9012",
            "cam1_time": "10:14:22",
            "cam2_time": "10:15:11",
            "travel_sec": 49,
            "color_name": "Silver Grey",
            "color_sim": 34.2,
            "rgb": (155, 162, 174),
            "note": "Rejected — low plate & color match",
        },
        {
            "vehicle_id": "V-112",
            "cam1_plate": "KA01MJ4821",
            "cam2_plate": "KA01HK4819",
            "cam1_time": "10:14:22",
            "cam2_time": "10:15:42",
            "travel_sec": 80,
            "color_name": "Navy Blue",
            "color_sim": 42.8,
            "rgb": (48, 86, 152),
            "note": "Rejected — similar plate digits, wrong color",
        },
    ]

    candidates: List[Dict[str, Any]] = []
    for item in candidates_raw:
        p_sim = compute_plate_similarity(item["cam1_plate"], item["cam2_plate"])
        score = compute_fusion_score(p_sim, item["color_sim"], plate_weight, color_weight)
        candidates.append(
            {
                **item,
                "plate_sim": p_sim,
                "fusion_score": score,
            }
        )

    candidates.sort(key=lambda c: c["fusion_score"], reverse=True)
    best = candidates[0]
    avg_speed_kmh = round((distance_m / best["travel_sec"]) * 3.6, 1) if best["travel_sec"] > 0 else 0.0

    return {
        "best": best,
        "candidates": candidates,
        "avg_speed_kmh": avg_speed_kmh,
        "distance_m": distance_m,
        "cam1_frame": make_cctv_frame(
            cam_name="CAM-01 (Junction A)",
            timestamp="2026-12-26 10:14:22",
            plate_label="KA01MJ4821",
            match_label="Detected (98%)",
            target_color=(190, 48, 56),
            target_pos=(250, 175),
            extra_car=(65, 160, (148, 156, 168), "KA05AB9012"),
            seed_offset=1,
        ),
        "cam2_frame": make_cctv_frame(
            cam_name="CAM-02 (Junction B)",
            timestamp="2026-12-26 10:15:00",
            plate_label="KA01M?482?",
            match_label=f"Match {best['fusion_score']}%",
            target_color=(190, 48, 56),
            target_pos=(365, 185),
            extra_car=(120, 158, (48, 86, 152), "KA01HK4819"),
            seed_offset=4,
        ),
        "cam1_crop": make_crop_image((190, 48, 56), "KA01MJ4821", "Cam 1 Crop • 10:14:22"),
        "cam2_crop": make_crop_image((190, 48, 56), "KA01M?482?", "Cam 2 Crop • 10:15:00 (blur)"),
    }
