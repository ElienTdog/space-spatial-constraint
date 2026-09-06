#!/usr/bin/env python3
"""Detect scale anchors with a real YOLO model and emit skill references."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from spatial_measurement_core import deduplicate_dict_references


DEFAULT_MODEL_PATH = Path(
    os.environ.get(
        "SPATIAL_YOLO_MODEL",
        Path(__file__).resolve().parents[2] / "yolo_workspace" / "models" / "yolo11s.pt",
    )
)
DEFAULT_YOLO_WORLD_MODEL_PATH = Path(
    os.environ.get(
        "SPATIAL_YOLO_WORLD_MODEL",
        Path(__file__).resolve().parents[2] / "yolo_workspace" / "yolov8s-worldv2.pt",
    )
)
DEFAULT_CLIP_ROOT = Path(
    os.environ.get(
        "SPATIAL_CLIP_ROOT",
        Path(__file__).resolve().parents[2] / "CLIP-main" / "CLIP-main",
    )
)

ANCHOR_STANDARDS: Dict[str, Dict[str, Any]] = {
    "person": {"real_height": 1.70, "priority": 1, "confidence_weight": 0.85},
    "chair": {"real_height": 0.45, "priority": 3, "confidence_weight": 0.55},
    "bench": {"real_height": 0.45, "priority": 2, "confidence_weight": 0.60},
    "couch": {"real_height": 0.85, "priority": 4, "confidence_weight": 0.50},
}

SIGN_PROMPTS = [
    "sign",
    "board",
    "indicator",
    "text",
    "panel",
    "notice",
    "plaque",
    "direction sign",
    "gate sign",
    "airport sign",
    "information board",
]
SIGN_STANDARD = {
    "real_height": 0.60,
    "priority": 2,
    "confidence_weight": 0.70,
}
SIGN_MODES = {"off", "auto", "required"}
ANCHOR_SELECTION_MODES = {"broad", "curated"}
DEFAULT_MAX_CALIBRATION_ANCHORS = 5
DEFAULT_SIGN_MIN_PIXEL_HEIGHT = 120.0
CURATION_DIVERSITY_MIN_SCORE = 3.0


def log(message: str) -> None:
    print(f"[yolo_anchor_detector] {message}", file=sys.stderr, flush=True)


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def patch_inspect_for_torch_import() -> None:
    import inspect

    original_getsource = inspect.getsource

    def safe_getsource(obj: Any) -> str:
        try:
            return original_getsource(obj)
        except OSError:
            return ""

    inspect.getsource = safe_getsource


def read_image(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image: {path}")
    encoded.tofile(str(path))


def add_clip_root(clip_root: Optional[Path]) -> None:
    if clip_root is None:
        return
    if not clip_root.exists():
        raise FileNotFoundError(f"clip_root_not_found: {clip_root}")
    root = str(clip_root)
    if root not in sys.path:
        sys.path.insert(0, root)


def configure_clip_cache(cache_root: Optional[Path]) -> None:
    if cache_root is None:
        return
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(cache_root)
    os.environ["HOME"] = str(cache_root)


def clip_bbox(bbox: Sequence[float], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = bbox
    return [
        int(max(0, min(width - 1, round(x1)))),
        int(max(0, min(height - 1, round(y1)))),
        int(max(0, min(width - 1, round(x2)))),
        int(max(0, min(height - 1, round(y2)))),
    ]


def draw_references(image: np.ndarray, references: List[Dict[str, Any]], raw_count: int) -> np.ndarray:
    import cv2

    canvas = image.copy()
    colors = {
        "person": (0, 0, 255),
        "bench": (0, 170, 255),
        "chair": (0, 200, 0),
        "couch": (180, 80, 255),
        "sign": (255, 0, 255),
    }
    cv2.putText(
        canvas,
        f"YOLO anchor references: kept {len(references)} / raw {raw_count}",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.25,
        (0, 0, 0),
        7,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"YOLO anchor references: kept {len(references)} / raw {raw_count}",
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.25,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    for idx, ref in enumerate(references, 1):
        x1, y1, x2, y2 = ref["bbox"]
        color = colors.get(ref["class"], (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 5)
        label = (
            f"{idx}. {ref['class']} conf={ref['confidence']:.2f} "
            f"h={ref['pixel_height']:.0f}px real={ref['real_height']:.2f}m"
        )
        label_y = max(40, y1 - 14)
        cv2.putText(canvas, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(canvas, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    return canvas


def front_facing_sign_check(image: np.ndarray, bbox: Sequence[int]) -> Dict[str, Any]:
    """Conservatively accept only roughly front-facing sign detections."""
    import cv2

    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    pixel_width = x2 - x1
    pixel_height = y2 - y1
    metrics: Dict[str, Any] = {
        "pixel_width": float(pixel_width),
        "pixel_height": float(pixel_height),
    }

    if pixel_width <= 0 or pixel_height <= 0:
        return {"accepted": False, "reason": "invalid_bbox", "metrics": metrics}

    margin = max(3, int(min(width, height) * 0.003))
    if x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin:
        return {"accepted": False, "reason": "sign_touches_image_edge", "metrics": metrics}

    aspect_ratio = pixel_width / pixel_height
    metrics["aspect_ratio"] = float(aspect_ratio)
    if aspect_ratio < 1.2 or aspect_ratio > 12.0:
        return {"accepted": False, "reason": "sign_aspect_ratio_out_of_range", "metrics": metrics}

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return {"accepted": False, "reason": "empty_sign_crop", "metrics": metrics}

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    min_line_length = max(20, int(pixel_width * 0.35))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, int(min(pixel_width, pixel_height) * 0.25)),
        minLineLength=min_line_length,
        maxLineGap=max(4, int(pixel_width * 0.04)),
    )
    if lines is None:
        return {"accepted": False, "reason": "sign_front_facing_unknown", "metrics": metrics}

    horizontal_angles = []
    vertical_angles = []
    for line in lines[:, 0, :]:
        lx1, ly1, lx2, ly2 = [float(v) for v in line]
        length = float(np.hypot(lx2 - lx1, ly2 - ly1))
        if length < min_line_length:
            continue
        angle = abs(float(np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))))
        angle = min(angle, 180.0 - angle)
        if angle <= 10.0:
            horizontal_angles.append(angle)
        elif abs(angle - 90.0) <= 12.0:
            vertical_angles.append(angle)

    metrics["horizontal_line_count"] = len(horizontal_angles)
    metrics["vertical_line_count"] = len(vertical_angles)
    metrics["max_horizontal_skew_degrees"] = float(max(horizontal_angles)) if horizontal_angles else None

    if not horizontal_angles:
        return {"accepted": False, "reason": "sign_front_facing_unknown", "metrics": metrics}
    if max(horizontal_angles) > 10.0:
        return {"accepted": False, "reason": "sign_not_front_facing", "metrics": metrics}

    return {"accepted": True, "reason": "front_facing_sign", "metrics": metrics}


def bbox_edge_clearance(bbox: Sequence[int], width: int, height: int) -> float:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return float(min(x1, y1, width - x2, height - y2))


def anchor_quality_score(ref: Dict[str, Any], image_shape: Sequence[int]) -> Dict[str, Any]:
    height, width = int(image_shape[0]), int(image_shape[1])
    pixel_height = max(0.0, float(ref.get("pixel_height", 0.0)))
    pixel_width = max(0.0, float(ref.get("pixel_width", 0.0)))
    raw_confidence = float(ref.get("yolo_confidence", ref.get("confidence", 0.0)))
    weighted_confidence = float(ref.get("confidence", raw_confidence))
    class_name = str(ref.get("class", ""))
    aspect_ratio = pixel_width / pixel_height if pixel_height > 0 else 0.0
    clearance = bbox_edge_clearance(ref.get("bbox", [0, 0, 0, 0]), width, height)
    edge_score = max(0.0, min(1.0, clearance / max(1.0, min(width, height) * 0.025)))
    height_score = max(0.0, min(1.0, pixel_height / max(1.0, height * 0.20)))
    notes: List[str] = []

    class_base = {
        "person": 1.00,
        "sign": 0.95,
        "bench": 0.72,
        "chair": 0.62,
        "couch": 0.58,
    }.get(class_name, 0.45)

    completeness = 0.65
    if class_name == "person":
        if 0.18 <= aspect_ratio <= 0.75:
            completeness = 1.0
            notes.append("person_full_body_like_aspect")
        else:
            completeness = 0.45
            notes.append("person_unusual_aspect")
    elif class_name == "sign":
        front_facing = ref.get("front_facing_check", {})
        metrics = front_facing.get("metrics", {})
        skew = metrics.get("max_horizontal_skew_degrees")
        line_count = int(metrics.get("horizontal_line_count") or 0)
        if front_facing.get("accepted"):
            completeness = 0.9 + min(0.1, line_count * 0.01)
            notes.append("front_facing_sign")
        if skew is not None and float(skew) <= 3.0:
            completeness += 0.08
            notes.append("low_sign_skew")
        completeness = min(1.0, completeness)
    elif class_name in {"chair", "bench", "couch"}:
        if 0.35 <= aspect_ratio <= 2.5:
            completeness = 0.82
            notes.append("furniture_plausible_aspect")
        else:
            completeness = 0.50
            notes.append("furniture_unusual_aspect")

    if edge_score < 0.7:
        notes.append("near_image_edge")
    if height_score > 0.7:
        notes.append("large_visible_anchor")

    score = (
        class_base * 1.15
        + raw_confidence * 1.10
        + weighted_confidence * 0.75
        + height_score * 1.15
        + completeness * 0.85
        + edge_score * 0.45
    )
    return {
        "score": float(score),
        "notes": notes,
        "metrics": {
            "raw_confidence": raw_confidence,
            "weighted_confidence": weighted_confidence,
            "height_score": float(height_score),
            "edge_score": float(edge_score),
            "aspect_ratio": float(aspect_ratio),
        },
    }


def curate_anchor_references(
    candidates: List[Dict[str, Any]],
    image_shape: Sequence[int],
    max_calibration_anchors: int,
    sign_min_pixel_height: float,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    eligible: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for ref in candidates:
        if ref.get("class") == "sign" and float(ref.get("pixel_height", 0.0)) < sign_min_pixel_height:
            rejected.append({
                **ref,
                "rejected_reason": "sign_too_small_for_calibration",
                "sign_min_pixel_height": float(sign_min_pixel_height),
            })
            continue
        quality = anchor_quality_score(ref, image_shape)
        item = dict(ref)
        item["selection_score"] = round(float(quality["score"]), 6)
        item["selection_notes"] = quality["notes"]
        item["selection_metrics"] = quality["metrics"]
        eligible.append(item)

    selected: List[Dict[str, Any]] = []
    remaining = eligible[:]
    best_by_class: Dict[str, Dict[str, Any]] = {}
    for item in remaining:
        class_name = str(item.get("class", ""))
        if class_name not in best_by_class or item["selection_score"] > best_by_class[class_name]["selection_score"]:
            best_by_class[class_name] = item

    class_representatives = sorted(
        (item for item in best_by_class.values() if item["selection_score"] >= CURATION_DIVERSITY_MIN_SCORE),
        key=lambda item: (
            -float(item["selection_score"]),
            int(item.get("anchor_priority", 99)),
            -float(item.get("pixel_height", 0.0)),
        ),
    )
    for item in class_representatives:
        if len(selected) >= max_calibration_anchors:
            break
        selected.append(item)
        remaining.remove(item)

    while remaining and len(selected) < max_calibration_anchors:
        class_counts = {
            class_name: sum(1 for item in selected if item.get("class") == class_name)
            for class_name in {item.get("class") for item in remaining}
        }
        best_index = max(
            range(len(remaining)),
            key=lambda idx: (
                remaining[idx]["selection_score"] - 0.45 * class_counts.get(remaining[idx].get("class"), 0),
                -int(remaining[idx].get("anchor_priority", 99)),
                float(remaining[idx].get("pixel_height", 0.0)),
            ),
        )
        selected.append(remaining.pop(best_index))

    for order, item in enumerate(selected, 1):
        item["selection_order"] = order

    for item in remaining:
        rejected.append({**item, "rejected_reason": "not_selected_by_anchor_curation"})

    selected.sort(key=lambda item: int(item.get("selection_order", 999)))
    return selected, rejected


def append_standard_detections(
    results: Any,
    image: np.ndarray,
    model_name: str,
    min_pixel_height: float,
    raw_detections: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    rejected: List[Dict[str, Any]],
) -> None:
    height, width = image.shape[:2]
    for result in results:
        boxes = result.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            class_name = result.names[cls_id]
            conf = float(boxes.conf[i].item())
            bbox = clip_bbox(boxes.xyxy[i].cpu().numpy().tolist(), width, height)
            x1, y1, x2, y2 = bbox
            pixel_height = float(y2 - y1)
            pixel_width = float(x2 - x1)
            raw_item = {
                "class": class_name,
                "confidence": conf,
                "bbox": bbox,
                "pixel_height": pixel_height,
                "pixel_width": pixel_width,
                "detector": model_name,
            }
            raw_detections.append(raw_item)

            if class_name not in ANCHOR_STANDARDS:
                rejected.append({**raw_item, "rejected_reason": "unsupported_anchor_class"})
                continue
            if x2 <= x1 or y2 <= y1:
                rejected.append({**raw_item, "rejected_reason": "invalid_bbox"})
                continue
            if pixel_height < min_pixel_height:
                rejected.append({**raw_item, "rejected_reason": "pixel_height_too_small"})
                continue

            standard = ANCHOR_STANDARDS[class_name]
            weighted_confidence = conf * float(standard["confidence_weight"])
            candidates.append({
                "class": class_name,
                "name": f"yolo_{class_name}_{len(candidates) + 1}",
                "bbox": bbox,
                "pixel_height": pixel_height,
                "pixel_width": pixel_width,
                "real_height": float(standard["real_height"]),
                "confidence": weighted_confidence,
                "yolo_confidence": conf,
                "size_source": f"built_in_anchor_standards:{class_name}.real_height",
                "detector": model_name,
                "anchor_priority": int(standard["priority"]),
            })


def append_sign_detections(
    results: Any,
    image: np.ndarray,
    model_name: str,
    sign_confidence_weight: float,
    sign_real_height: float,
    min_pixel_height: float,
    raw_detections: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    rejected: List[Dict[str, Any]],
) -> int:
    height, width = image.shape[:2]
    accepted_count = 0
    for result in results:
        boxes = result.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            detected_class = result.names[cls_id]
            conf = float(boxes.conf[i].item())
            bbox = clip_bbox(boxes.xyxy[i].cpu().numpy().tolist(), width, height)
            x1, y1, x2, y2 = bbox
            pixel_height = float(y2 - y1)
            pixel_width = float(x2 - x1)
            raw_item = {
                "class": "sign",
                "detected_class": detected_class,
                "confidence": conf,
                "bbox": bbox,
                "pixel_height": pixel_height,
                "pixel_width": pixel_width,
                "detector": model_name,
            }
            raw_detections.append(raw_item)

            if x2 <= x1 or y2 <= y1:
                rejected.append({**raw_item, "rejected_reason": "invalid_bbox"})
                continue
            if pixel_height < min_pixel_height:
                rejected.append({**raw_item, "rejected_reason": "pixel_height_too_small"})
                continue

            front_facing = front_facing_sign_check(image, bbox)
            if not front_facing["accepted"]:
                rejected.append({
                    **raw_item,
                    "rejected_reason": front_facing["reason"],
                    "front_facing_check": front_facing,
                })
                continue

            accepted_count += 1
            weighted_confidence = conf * sign_confidence_weight
            candidates.append({
                "class": "sign",
                "name": f"yolo_world_sign_{accepted_count}",
                "detected_class": detected_class,
                "bbox": bbox,
                "pixel_height": pixel_height,
                "pixel_width": pixel_width,
                "real_height": float(sign_real_height),
                "confidence": weighted_confidence,
                "yolo_confidence": conf,
                "size_source": "built_in_anchor_standards:airport_sign.real_height",
                "detector": model_name,
                "anchor_priority": int(SIGN_STANDARD["priority"]),
                "front_facing_check": front_facing,
            })
    return accepted_count


def detect_yolo_anchors(
    image_path: Path,
    output_json: Path,
    output_vis: Path,
    raw_json: Optional[Path] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    confidence: float = 0.20,
    min_pixel_height: float = 30.0,
    max_per_class: int = 6,
    image_size: int = 1280,
    sign_mode: str = "auto",
    yolo_world_model_path: Path = DEFAULT_YOLO_WORLD_MODEL_PATH,
    sign_confidence: float = 0.05,
    sign_image_size: int = 1280,
    clip_root: Optional[Path] = DEFAULT_CLIP_ROOT,
    sign_real_height: float = float(SIGN_STANDARD["real_height"]),
    clip_cache_root: Optional[Path] = None,
    anchor_selection: str = "curated",
    max_calibration_anchors: int = DEFAULT_MAX_CALIBRATION_ANCHORS,
    sign_min_pixel_height: float = DEFAULT_SIGN_MIN_PIXEL_HEIGHT,
) -> Dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"image_not_found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"yolo_model_not_found: {model_path}")
    if sign_mode not in SIGN_MODES:
        raise ValueError(f"unsupported_sign_mode: {sign_mode}")
    if anchor_selection not in ANCHOR_SELECTION_MODES:
        raise ValueError(f"unsupported_anchor_selection: {anchor_selection}")
    if sign_mode == "required" and not yolo_world_model_path.exists():
        raise FileNotFoundError(f"yolo_world_model_not_found: {yolo_world_model_path}")

    try:
        patch_inspect_for_torch_import()
        log("importing ultralytics.YOLO")
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f"yolo_import_failed: {exc}") from exc

    log("reading image")
    image = read_image(image_path)
    height, width = image.shape[:2]
    log(f"loading model: {model_path}")
    model = YOLO(str(model_path))
    log(f"running prediction imgsz={image_size} conf={confidence}")
    results = model.predict(source=str(image_path), conf=confidence, imgsz=image_size, verbose=False)
    log("prediction complete")

    raw_detections: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    detector_reports: Dict[str, Any] = {
        "standard_yolo": {
            "model": str(model_path),
            "confidence": confidence,
            "image_size": image_size,
        }
    }

    append_standard_detections(
        results,
        image,
        Path(model_path).name,
        min_pixel_height,
        raw_detections,
        candidates,
        rejected,
    )

    accepted_sign_count = 0
    if sign_mode != "off":
        try:
            if not yolo_world_model_path.exists():
                raise FileNotFoundError(f"yolo_world_model_not_found: {yolo_world_model_path}")
            add_clip_root(clip_root)
            configure_clip_cache(clip_cache_root or output_json.parent / "clip_cache")
            log(f"loading YOLO-World model: {yolo_world_model_path}")
            yolo_world = YOLO(str(yolo_world_model_path))
            yolo_world.set_classes(SIGN_PROMPTS)
            log(f"running sign prediction imgsz={sign_image_size} conf={sign_confidence}")
            sign_results = yolo_world.predict(
                source=str(image_path),
                conf=sign_confidence,
                imgsz=sign_image_size,
                verbose=False,
            )
            log("sign prediction complete")
            accepted_sign_count = append_sign_detections(
                sign_results,
                image,
                Path(yolo_world_model_path).name,
                float(SIGN_STANDARD["confidence_weight"]),
                sign_real_height,
                min_pixel_height,
                raw_detections,
                candidates,
                rejected,
            )
            detector_reports["sign_yolo_world"] = {
                "model": str(yolo_world_model_path),
                "confidence": sign_confidence,
                "image_size": sign_image_size,
                "prompts": SIGN_PROMPTS,
                "mode": sign_mode,
                "accepted_sign_count": accepted_sign_count,
                "real_height": sign_real_height,
            }
            if sign_mode == "required" and accepted_sign_count < 1:
                raise RuntimeError("required_sign_anchor_not_found_or_not_front_facing")
        except Exception as exc:
            if sign_mode == "required":
                raise
            detector_reports["sign_yolo_world"] = {
                "model": str(yolo_world_model_path),
                "confidence": sign_confidence,
                "image_size": sign_image_size,
                "prompts": SIGN_PROMPTS,
                "mode": sign_mode,
                "accepted_sign_count": 0,
                "error": str(exc),
            }
            rejected.append({
                "class": "sign",
                "detector": Path(yolo_world_model_path).name,
                "rejected_reason": "sign_detector_unavailable",
                "error": str(exc),
            })

    candidates.sort(key=lambda item: (item["anchor_priority"], -item["confidence"], -item["pixel_height"]))
    deduped, dedup_rejected = deduplicate_dict_references(
        candidates,
        iou_threshold=0.3,
        max_per_class=max_per_class,
    )
    rejected.extend(dedup_rejected)
    if anchor_selection == "curated":
        kept, curation_rejected = curate_anchor_references(
            deduped,
            image.shape[:2],
            max(1, int(max_calibration_anchors)),
            float(sign_min_pixel_height),
        )
        rejected.extend(curation_rejected)
    else:
        kept = deduped

    if sign_mode == "required" and not any(ref.get("class") == "sign" for ref in kept):
        raise RuntimeError("required_sign_anchor_not_selected_for_calibration")

    output = {
        "image": str(image_path),
        "model": str(model_path),
        "image_size": {"width": width, "height": height},
        "references": kept,
        "rejected": rejected,
        "raw_detection_count": len(raw_detections),
        "kept_count": len(kept),
        "params": {
            "confidence": confidence,
            "min_pixel_height": min_pixel_height,
            "max_per_class": max_per_class,
            "image_size": image_size,
            "allowed_anchor_classes": list(ANCHOR_STANDARDS),
            "sign_mode": sign_mode,
            "sign_confidence": sign_confidence,
            "sign_image_size": sign_image_size,
            "sign_real_height": sign_real_height,
            "sign_prompts": SIGN_PROMPTS,
            "anchor_selection": anchor_selection,
            "max_calibration_anchors": max_calibration_anchors,
            "sign_min_pixel_height": sign_min_pixel_height,
        },
        "detectors": detector_reports,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(make_json_safe(output), f, ensure_ascii=False, indent=2)

    if raw_json is not None:
        raw_json.parent.mkdir(parents=True, exist_ok=True)
        with raw_json.open("w", encoding="utf-8") as f:
            json.dump(make_json_safe({
                "image": str(image_path),
                "model": str(model_path),
                "detectors": detector_reports,
                "raw_detections": raw_detections,
            }), f, ensure_ascii=False, indent=2)

    save_image(output_vis, draw_references(image, kept, len(raw_detections)))
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect YOLO anchor references for spatial calibration.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-vis", required=True)
    parser.add_argument("--raw-json", default=None)
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--min-pixel-height", type=float, default=30.0)
    parser.add_argument("--max-per-class", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--sign-mode", choices=sorted(SIGN_MODES), default="auto")
    parser.add_argument("--yolo-world-model", default=str(DEFAULT_YOLO_WORLD_MODEL_PATH))
    parser.add_argument("--sign-confidence", type=float, default=0.05)
    parser.add_argument("--sign-imgsz", type=int, default=1280)
    parser.add_argument("--clip-root", default=str(DEFAULT_CLIP_ROOT))
    parser.add_argument("--clip-cache-root", default=None)
    parser.add_argument("--sign-real-height", type=float, default=float(SIGN_STANDARD["real_height"]))
    parser.add_argument("--anchor-selection", choices=sorted(ANCHOR_SELECTION_MODES), default="curated")
    parser.add_argument("--max-calibration-anchors", type=int, default=DEFAULT_MAX_CALIBRATION_ANCHORS)
    parser.add_argument("--sign-min-pixel-height", type=float, default=DEFAULT_SIGN_MIN_PIXEL_HEIGHT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = detect_yolo_anchors(
            Path(args.image),
            Path(args.output_json),
            Path(args.output_vis),
            Path(args.raw_json) if args.raw_json else None,
            Path(args.model),
            args.confidence,
            args.min_pixel_height,
            args.max_per_class,
            args.imgsz,
            args.sign_mode,
            Path(args.yolo_world_model),
            args.sign_confidence,
            args.sign_imgsz,
            Path(args.clip_root) if args.clip_root else None,
            args.sign_real_height,
            Path(args.clip_cache_root) if args.clip_cache_root else None,
            args.anchor_selection,
            args.max_calibration_anchors,
            args.sign_min_pixel_height,
        )
        print(json.dumps(make_json_safe({
            "success": True,
            "output_json": args.output_json,
            "output_vis": args.output_vis,
            "raw_detection_count": report["raw_detection_count"],
            "kept_count": report["kept_count"],
        }), ensure_ascii=False, indent=2))
        return 0 if report["kept_count"] >= 2 else 2
    except RuntimeError as exc:
        reason = "yolo_import_failed" if "yolo_import_failed" in str(exc) else "yolo_failed"
        print(json.dumps({"success": False, "failure_reasons": [reason], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    except FileNotFoundError as exc:
        reason = "yolo_model_not_found" if "yolo_model_not_found" in str(exc) else "file_not_found"
        print(json.dumps({"success": False, "failure_reasons": [reason], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"success": False, "failure_reasons": ["yolo_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
