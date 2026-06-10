#!/usr/bin/env python3
"""Detect scale anchors with a real YOLO model and emit skill references."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from spatial_measurement_core import deduplicate_dict_references


DEFAULT_MODEL_PATH = Path(
    "/Users/bytedance/Documents/毕业设计中后期/中期后进展/yolo_workspace/models/yolo11s.pt"
)

ANCHOR_STANDARDS: Dict[str, Dict[str, Any]] = {
    "person": {"real_height": 1.70, "priority": 1, "confidence_weight": 0.85},
    "chair": {"real_height": 0.45, "priority": 3, "confidence_weight": 0.55},
    "bench": {"real_height": 0.45, "priority": 2, "confidence_weight": 0.60},
    "couch": {"real_height": 0.85, "priority": 4, "confidence_weight": 0.50},
}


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
) -> Dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"image_not_found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"yolo_model_not_found: {model_path}")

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
                "detector": Path(model_path).name,
                "anchor_priority": int(standard["priority"]),
            })

    candidates.sort(key=lambda item: (item["anchor_priority"], -item["confidence"], -item["pixel_height"]))
    kept, dedup_rejected = deduplicate_dict_references(
        candidates,
        iou_threshold=0.3,
        max_per_class=max_per_class,
    )
    rejected.extend(dedup_rejected)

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
        },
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
