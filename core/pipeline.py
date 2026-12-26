"""
Real Part 1 AI Pipeline for NEMESIS Multi-Camera Vehicle Tracker.

Uses:
- OpenCV for frame sampling, sharpest-frame selection & HSV color matching
- Pre-trained YOLOv8n for vehicle detection (no training required)
- EasyOCR for partial/full license plate reading with confidence scores
- RapidFuzz (Levenshtein ratio) for partial plate text similarity
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidfuzz import fuzz

# COCO vehicle class IDs in YOLOv8
VEHICLE_CLASSES: Dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

ProgressCallback = Optional[Callable[[float, str], None]]


@dataclass
class VehicleTrack:
    track_id: str
    cam_label: str
    vehicle_type: str
    best_frame_idx: int
    best_time_sec: float
    best_bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    best_score: float  # sharpness * area heuristic
    best_frame_bgr: np.ndarray
    best_crop_bgr: np.ndarray
    hist: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    color_name: str = "Unknown"
    plate_text: str = ""
    plate_conf: float = 0.0
    plate_crop_bgr: Optional[np.ndarray] = None
    plate_det_conf: float = 0.0
    det_conf: float = 0.0
    all_positions: List[Tuple[int, float, Tuple[int, int]]] = field(default_factory=list)


def _format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


def _encode_png(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    return buf.tobytes() if ok else b""


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _sharpness_score(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    area = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    # Favor sharp and reasonably large vehicle crops
    return (lap_var ** 0.5) * (area ** 0.35)


def extract_color_features(crop_bgr: np.ndarray) -> Tuple[np.ndarray, str]:
    """Compute a normalized HSV histogram + simple color name from the vehicle body."""
    if crop_bgr.size == 0:
        return np.zeros((16 * 8,), dtype=np.float32), "Unknown"

    h, w = crop_bgr.shape[:2]
    # Focus on center body region to reduce road/sky/tire noise
    y1, y2 = int(h * 0.25), int(h * 0.78)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    body = crop_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if body.size == 0:
        body = crop_bgr

    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    # Simple dominant color naming using median S/V and mean hue
    sat = float(np.median(hsv[:, :, 1]))
    val = float(np.median(hsv[:, :, 2]))
    if val < 58:
        color_name = "Black / Dark"
    elif sat < 45:
        if val > 185:
            color_name = "White"
        else:
            color_name = "Silver / Grey"
    else:
        hue_vals = hsv[:, :, 0][hsv[:, :, 1] >= 45]
        hue = float(np.median(hue_vals)) if hue_vals.size > 0 else float(np.median(hsv[:, :, 0]))
        if hue < 10 or hue >= 168:
            color_name = "Red"
        elif hue < 24:
            color_name = "Orange / Brown"
        elif hue < 36:
            color_name = "Yellow / Gold"
        elif hue < 82:
            color_name = "Green"
        elif hue < 130:
            color_name = "Blue"
        else:
            color_name = "Purple / Maroon"

    return hist, color_name


def color_similarity_pct(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Compare two normalized HSV histograms and return similarity (0 to 100)."""
    if hist_a.size == 0 or hist_b.size == 0:
        return 0.0
    corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    # Map correlation [-1, 1] smoothly to [0, 100]
    pct = max(0.0, min(100.0, (corr + 0.1) / 1.1 * 100.0))
    return round(pct, 1)


def _clean_plate_text(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _plate_candidate_score(text: str, conf: float) -> float:
    """Prefer medium-length alphanumeric strings that look like license plates."""
    n = len(text)
    if n < 3:
        return 0.0
    has_alpha = any(ch.isalpha() for ch in text)
    has_digit = any(ch.isdigit() for ch in text)
    bonus = 0.25 if (has_alpha and has_digit) else 0.0
    length_factor = 1.0 if 5 <= n <= 12 else 0.72
    return (conf + bonus) * length_factor


def _ocr_single_variant(img_gray: np.ndarray, ocr_reader: Any) -> Tuple[str, float, float]:
    """Run EasyOCR on one preprocessed grayscale plate variant and score the best text."""
    try:
        results = ocr_reader.readtext(
            img_gray,
            detail=1,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            paragraph=False,
        )
    except Exception:
        return "", 0.0, 0.0

    best_text = ""
    best_conf = 0.0
    best_rank = 0.0
    parts: List[Tuple[str, float]] = []

    for _bbox, raw_text, conf in results:
        cleaned = _clean_plate_text(raw_text)
        if len(cleaned) >= 2:
            parts.append((cleaned, float(conf)))
        rank = _plate_candidate_score(cleaned, float(conf))
        if rank > best_rank:
            best_rank = rank
            best_text = cleaned
            best_conf = float(conf)

    # Combine split plate lines / tokens (e.g. "KA01" + "MJ4821")
    if len(parts) >= 2:
        combined = _clean_plate_text("".join(p[0] for p in parts[:3]))
        avg_conf = sum(p[1] for p in parts[:3]) / min(3, len(parts))
        if 4 <= len(combined) <= 12:
            rank = _plate_candidate_score(combined, avg_conf) * 1.08
            if rank > best_rank:
                best_rank = rank
                best_text = combined
                best_conf = avg_conf

    return best_text, best_conf, best_rank


def read_plate_from_crop(
    crop_bgr: np.ndarray,
    ocr_reader: Any,
    plate_model: Any = None,
    plate_conf_threshold: float = 0.22,
) -> Tuple[str, float, Optional[np.ndarray], float]:
    """
    Detect the exact license plate box inside a vehicle crop using the dedicated
    YOLOv8 plate detector, upscale it, and run EasyOCR on multiple contrast variants.

    Returns (cleaned_text, ocr_conf_0_to_100, plate_crop_bgr_or_None, plate_det_conf_0_to_100).
    """
    if crop_bgr.size == 0:
        return "", 0.0, None, 0.0

    plate_crop: Optional[np.ndarray] = None
    plate_det_conf = 0.0

    if plate_model is not None:
        h, w = crop_bgr.shape[:2]
        try:
            det_results = plate_model.predict(crop_bgr, conf=plate_conf_threshold, verbose=False)
            boxes = det_results[0].boxes if det_results else None
        except Exception:
            boxes = None

        if boxes is None or len(boxes) == 0:
            # No license plate detected — do NOT blindly OCR random truck/body decals!
            return "", 0.0, None, 0.0

        # Pick the highest-confidence plate box
        best_box = max(boxes, key=lambda b: float(b.conf[0].item()))
        px1, py1, px2, py2 = [int(v) for v in best_box.xyxy[0].tolist()]
        plate_det_conf = round(float(best_box.conf[0].item()) * 100.0, 1)

        # Add small padding so edge characters aren't clipped
        pad_x = max(4, int((px2 - px1) * 0.10))
        pad_y = max(3, int((py2 - py1) * 0.14))
        px1, py1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
        px2, py2 = min(w, px2 + pad_x), min(h, py2 + pad_y)
        plate_crop = crop_bgr[py1:py2, px1:px2].copy()
        if plate_crop.size == 0:
            return "", 0.0, None, 0.0
    else:
        # Standalone plate image fallback when no detector is provided
        plate_crop = crop_bgr.copy()

    # Upscale tiny plate crops so EasyOCR can see individual characters
    ph, pw = plate_crop.shape[:2]
    target_w = 320
    scale = max(1.0, min(4.0, target_w / max(1, pw)))
    upscaled = cv2.resize(plate_crop, (int(pw * scale), int(ph * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    variant_clahe = clahe.apply(gray)
    variant_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, variant_otsu = cv2.threshold(variant_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_text = ""
    best_conf = 0.0
    best_rank = 0.0
    for variant in (variant_clahe, variant_otsu):
        txt, conf, rank = _ocr_single_variant(variant, ocr_reader)
        if rank > best_rank:
            best_rank = rank
            best_text = txt
            best_conf = conf

    return best_text, round(best_conf * 100.0, 1), plate_crop, plate_det_conf


def plate_similarity_pct(plate_a: str, plate_b: str) -> float:
    """Normalized Levenshtein similarity (0 to 100)."""
    clean_a = _clean_plate_text(plate_a)
    clean_b = _clean_plate_text(plate_b)
    if not clean_a or not clean_b:
        return 0.0
    return round(float(fuzz.ratio(clean_a, clean_b)), 1)


def load_models(
    model_name: str = "yolov8n.pt",
    plate_model_path: str = "models/license_plate_detector.pt",
) -> Tuple[Any, Any, Any]:
    """Load pre-trained YOLOv8 vehicle detector, plate detector, and EasyOCR reader."""
    from ultralytics import YOLO
    import easyocr

    yolo_model = YOLO(model_name)
    plate_model = YOLO(plate_model_path) if Path(plate_model_path).exists() else None
    ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return yolo_model, plate_model, ocr_reader


def analyze_video(
    video_path: str | Path,
    cam_prefix: str,
    cam_label: str,
    yolo_model: Any,
    ocr_reader: Any,
    plate_model: Any = None,
    max_samples: int = 16,
    conf_threshold: float = 0.35,
    max_vehicles: int = 6,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """
    Sample frames from a video, detect & group vehicles, extract sharpest crops,
    HSV color signatures, and partial OCR license plate readings.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    duration_sec = total_frames / fps if total_frames > 0 and fps > 0 else 0.0

    # Pick evenly spaced frame indices for fast CPU processing
    if total_frames > 0:
        sample_count = min(max_samples, max(1, total_frames))
        sample_indices = sorted(
            {int(round(i * (total_frames - 1) / max(1, sample_count - 1))) for i in range(sample_count)}
        )
    else:
        sample_indices = [i * max(1, int(fps)) for i in range(max_samples)]

    active_tracks: List[VehicleTrack] = []
    next_id = 1
    first_frame_bgr: Optional[np.ndarray] = None

    for s_idx, frame_idx in enumerate(sample_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if first_frame_bgr is None:
            first_frame_bgr = frame.copy()

        time_sec = frame_idx / fps if fps > 0 else float(s_idx)

        if progress_cb:
            pct = (s_idx / max(1, len(sample_indices))) * 0.65
            progress_cb(pct, f"{cam_label}: detecting vehicles (frame {s_idx + 1}/{len(sample_indices)})")

        results = yolo_model.predict(
            frame,
            conf=conf_threshold,
            classes=list(VEHICLE_CLASSES.keys()),
            verbose=False,
        )

        boxes = results[0].boxes if results else None
        if boxes is None or len(boxes) == 0:
            continue

        fh, fw = frame.shape[:2]
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 45 or bh < 35:
                continue

            cls_id = int(b.cls[0].item())
            det_conf = float(b.conf[0].item())
            v_type = VEHICLE_CLASSES.get(cls_id, "Vehicle")
            crop = frame[y1:y2, x1:x2].copy()
            score = _sharpness_score(crop) * (0.7 + 0.3 * det_conf)
            hist, color_name = extract_color_features(crop)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Match to existing track in same camera (IoU OR close color + nearby position)
            matched_track: Optional[VehicleTrack] = None
            best_link = 0.0
            for tr in active_tracks:
                if tr.vehicle_type != v_type:
                    continue
                iou_val = _iou((x1, y1, x2, y2), tr.best_bbox)
                col_val = color_similarity_pct(hist, tr.hist) / 100.0
                last_idx = tr.all_positions[-1][0]
                frame_gap = abs(frame_idx - last_idx)
                link_score = 0.0
                if iou_val >= 0.25:
                    link_score = iou_val + 0.35
                elif frame_gap <= max(15, int(fps * 2.5)) and col_val >= 0.80:
                    link_score = col_val * 0.72
                if link_score > best_link:
                    best_link = link_score
                    matched_track = tr

            if matched_track is not None and best_link >= 0.55:
                matched_track.all_positions.append((frame_idx, time_sec, (cx, cy)))
                if score > matched_track.best_score:
                    matched_track.best_score = score
                    matched_track.best_frame_idx = frame_idx
                    matched_track.best_time_sec = time_sec
                    matched_track.best_bbox = (x1, y1, x2, y2)
                    matched_track.best_frame_bgr = frame.copy()
                    matched_track.best_crop_bgr = crop
                    matched_track.hist = hist
                    matched_track.color_name = color_name
                    matched_track.det_conf = det_conf
            else:
                tr = VehicleTrack(
                    track_id=f"{cam_prefix}-V{next_id:02d}",
                    cam_label=cam_label,
                    vehicle_type=v_type,
                    best_frame_idx=frame_idx,
                    best_time_sec=time_sec,
                    best_bbox=(x1, y1, x2, y2),
                    best_score=score,
                    best_frame_bgr=frame.copy(),
                    best_crop_bgr=crop,
                    hist=hist,
                    color_name=color_name,
                    det_conf=round(det_conf * 100.0, 1),
                    all_positions=[(frame_idx, time_sec, (cx, cy))],
                )
                active_tracks.append(tr)
                next_id += 1

    cap.release()

    # Keep top sharpest/largest unique vehicles to stay fast on CPU
    active_tracks.sort(key=lambda t: t.best_score, reverse=True)
    selected_tracks = active_tracks[:max_vehicles]

    for idx, tr in enumerate(selected_tracks):
        if progress_cb:
            pct = 0.65 + (idx / max(1, len(selected_tracks))) * 0.35
            progress_cb(pct, f"{cam_label}: detecting & reading plate on {tr.track_id} ({idx + 1}/{len(selected_tracks)})")
        plate_text, plate_conf, plate_crop, plate_det_conf = read_plate_from_crop(
            tr.best_crop_bgr,
            ocr_reader,
            plate_model=plate_model,
        )
        tr.plate_text = plate_text
        tr.plate_conf = plate_conf
        tr.plate_crop_bgr = plate_crop
        tr.plate_det_conf = plate_det_conf

    if progress_cb:
        progress_cb(1.0, f"{cam_label}: done ({len(selected_tracks)} vehicles found)")

    return {
        "cam_label": cam_label,
        "duration_sec": round(duration_sec, 1),
        "fps": round(fps, 1),
        "total_frames": total_frames,
        "sampled_frames": len(sample_indices),
        "tracks": selected_tracks,
        "fallback_frame_bgr": first_frame_bgr,
    }


def draw_annotated_frame(
    track: VehicleTrack,
    badge_text: str,
    color_bgr: Tuple[int, int, int] = (94, 197, 34),
) -> bytes:
    """Draw a clean bounding box + label HUD onto the track's sharpest frame."""
    canvas = track.best_frame_bgr.copy()
    x1, y1, x2, y2 = track.best_bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color_bgr, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(0.95, canvas.shape[1] / 1100.0))
    thickness = 2
    (tw, th), _ = cv2.getTextSize(badge_text, font, scale, thickness)
    top_y = max(th + 14, y1)
    cv2.rectangle(canvas, (x1, top_y - th - 12), (x1 + tw + 14, top_y), color_bgr, -1)
    cv2.putText(canvas, badge_text, (x1 + 7, top_y - 6), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Top subtle camera strip
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (18, 22, 30), -1)
    hud = f"{track.cam_label}  |  t = {_format_timestamp(track.best_time_sec)}  |  {track.vehicle_type} ({track.color_name})"
    cv2.putText(canvas, hud, (12, 23), font, 0.55, (230, 236, 245), 1, cv2.LINE_AA)
    return _encode_png(canvas)


def draw_overview_frame(tracks: List[VehicleTrack], fallback_bgr: Optional[np.ndarray], label: str) -> bytes:
    """Render an annotated frame showing all detected vehicles if no match exists."""
    if not tracks:
        if fallback_bgr is None:
            return b""
        canvas = fallback_bgr.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), (18, 22, 30), -1)
        cv2.putText(canvas, f"{label}  |  No vehicles detected", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 120), 2, cv2.LINE_AA)
        return _encode_png(canvas)

    canvas = tracks[0].best_frame_bgr.copy()
    x1, y1, x2, y2 = tracks[0].best_bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 255), 3)
    plate_str = tracks[0].plate_text or "UNREADABLE"
    cv2.putText(canvas, f"{tracks[0].track_id} | {plate_str}", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2, cv2.LINE_AA)
    return _encode_png(canvas)


def match_vehicles_across_cameras(
    cam1_data: Dict[str, Any],
    cam2_data: Dict[str, Any],
    plate_weight: float = 0.6,
    color_weight: float = 0.4,
    distance_m: int = 420,
    min_match_threshold: float = 40.0,
) -> Dict[str, Any]:
    """Compare all Cam 1 vehicles vs Cam 2 vehicles using plate + color fusion."""
    tracks1: List[VehicleTrack] = cam1_data["tracks"]
    tracks2: List[VehicleTrack] = cam2_data["tracks"]

    pairs: List[Dict[str, Any]] = []
    for t1 in tracks1:
        for t2 in tracks2:
            col_sim = color_similarity_pct(t1.hist, t2.hist)
            has_both_plates = bool(t1.plate_text) and bool(t2.plate_text)
            if has_both_plates:
                p_sim = plate_similarity_pct(t1.plate_text, t2.plate_text)
                total_w = plate_weight + color_weight
                fusion = (p_sim * plate_weight + col_sim * color_weight) / total_w if total_w > 0 else col_sim
                mode_note = "Plate + Color Fusion"
            elif t1.plate_text or t2.plate_text:
                p_sim = 0.0
                # One plate unreadable: rely primarily on visual color match
                fusion = col_sim * 0.85
                mode_note = "Color-dominant (1 plate unreadable)"
            else:
                p_sim = 0.0
                fusion = col_sim * 0.80
                mode_note = "Color-only fallback (both plates unreadable)"

            type_bonus = 0.0 if t1.vehicle_type == t2.vehicle_type else -12.0
            fusion = round(max(0.0, min(100.0, fusion + type_bonus)), 1)
            time_gap = round(abs(t2.best_time_sec - t1.best_time_sec), 1)
            avg_speed = round((distance_m / time_gap) * 3.6, 1) if time_gap >= 1.0 else None

            pairs.append(
                {
                    "cam1_track": t1,
                    "cam2_track": t2,
                    "cam1_id": t1.track_id,
                    "cam2_id": t2.track_id,
                    "vehicle_type": f"{t1.vehicle_type}" if t1.vehicle_type == t2.vehicle_type else f"{t1.vehicle_type} / {t2.vehicle_type}",
                    "cam1_plate": t1.plate_text or "UNREADABLE",
                    "cam2_plate": t2.plate_text or "UNREADABLE",
                    "cam1_plate_conf": t1.plate_conf,
                    "cam2_plate_conf": t2.plate_conf,
                    "plate_sim": p_sim,
                    "color_sim": col_sim,
                    "fusion_score": fusion,
                    "cam1_time": _format_timestamp(t1.best_time_sec),
                    "cam2_time": _format_timestamp(t2.best_time_sec),
                    "time_gap_sec": time_gap,
                    "avg_speed_kmh": avg_speed,
                    "mode_note": mode_note,
                    "is_match": fusion >= min_match_threshold,
                }
            )

    pairs.sort(key=lambda p: p["fusion_score"], reverse=True)
    best = pairs[0] if pairs else None

    result: Dict[str, Any] = {
        "cam1_count": len(tracks1),
        "cam2_count": len(tracks2),
        "best": best,
        "candidates": pairs[:12],
        "distance_m": distance_m,
        "cam1_overview_png": draw_overview_frame(tracks1, cam1_data.get("fallback_frame_bgr"), cam1_data["cam_label"]),
        "cam2_overview_png": draw_overview_frame(tracks2, cam2_data.get("fallback_frame_bgr"), cam2_data["cam_label"]),
    }

    if best is not None:
        t1 = best["cam1_track"]
        t2 = best["cam2_track"]
        box_color = (94, 197, 34) if best["is_match"] else (0, 165, 255)
        tag = f"MATCH {best['fusion_score']}%" if best["is_match"] else f"BEST {best['fusion_score']}% (LOW)"
        result["cam1_match_png"] = draw_annotated_frame(t1, f"{t1.track_id} | {t1.plate_text or 'NO PLATE'}", box_color)
        result["cam2_match_png"] = draw_annotated_frame(t2, f"{tag} | {t2.plate_text or 'NO PLATE'}", box_color)
        result["cam1_crop_png"] = _encode_png(t1.best_crop_bgr)
        result["cam2_crop_png"] = _encode_png(t2.best_crop_bgr)

    return result
