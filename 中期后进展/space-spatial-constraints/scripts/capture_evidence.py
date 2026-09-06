#!/usr/bin/env python3
"""Capture validation, EXIF extraction, and immutable image normalization."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from acquisition_artifacts import file_reference, make_envelope, sha256_file
from acquisition_contracts import ContractError


SUPPORTED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png"}
EXIF_FIELDS = {
    "Make",
    "Model",
    "DateTimeOriginal",
    "FocalLength",
    "FocalLengthIn35mmFilm",
    "FocalPlaneXResolution",
    "FocalPlaneYResolution",
    "FocalPlaneResolutionUnit",
    "Orientation",
}


def _json_exif_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float)):
        return value
    try:
        numerator = float(value.numerator)
        denominator = float(value.denominator)
        return numerator / denominator
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return str(value)


def read_capture_metadata(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise ContractError(f"input_image_not_found:{path}")
    try:
        with Image.open(path) as source:
            source.verify()
        with Image.open(path) as source:
            image_format = str(source.format or "").upper()
            if image_format not in SUPPORTED_FORMATS:
                raise ContractError(f"unsupported_image_format:{image_format}")
            width, height = source.size
            exif = source.getexif()
            named = {
                ExifTags.TAGS.get(int(key), str(key)): _json_exif_value(value)
                for key, value in exif.items()
            }
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"input_image_decode_failed:{path.name}:{exc}") from exc
    if width <= 0 or height <= 0:
        raise ContractError(f"input_image_dimensions_invalid:{path.name}")
    return {
        "width": int(width),
        "height": int(height),
        "format": image_format,
        "media_type": SUPPORTED_FORMATS[image_format],
        "decoded_orientation": int(named.get("Orientation", 1) or 1),
        "exif": {
            key: named[key]
            for key in sorted(EXIF_FIELDS)
            if key in named
        },
    }


def normalize_image(source_path: Path, destination: Path) -> Tuple[int, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as source:
        normalized = ImageOps.exif_transpose(source).convert("RGB")
        width, height = normalized.size
        normalized.save(destination, format="PNG", optimize=False)
    return int(width), int(height)


def image_quality(path: Path) -> Dict[str, Any]:
    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    if image is None:
        raise ContractError(f"normalized_image_decode_failed:{path.name}")
    blur_variance = float(cv2.Laplacian(image, cv2.CV_64F).var())
    dark_ratio = float(np.mean(image <= 5))
    bright_ratio = float(np.mean(image >= 250))
    exposure_status = (
        "partial"
        if dark_ratio > 0.20 or bright_ratio > 0.20
        else "passed"
    )
    blur_status = "partial" if blur_variance < 40.0 else "passed"
    return {
        "blur_laplacian_variance": round(blur_variance, 6),
        "blur_status": blur_status,
        "dark_clipping_ratio": round(dark_ratio, 8),
        "bright_clipping_ratio": round(bright_ratio, 8),
        "exposure_status": exposure_status,
        "threshold_calibration_status": "provisional",
    }


def capture_images(
    requested_images: Iterable[Mapping[str, str]],
    bundle_root: Path,
    request_id: str,
    producer: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    runtime_views: List[Dict[str, Any]] = []
    first_by_hash: Dict[str, str] = {}
    warnings: List[str] = []

    for item in requested_images:
        image_id = item["image_id"]
        source_path = Path(item["path"])
        actual_hash = sha256_file(source_path) if source_path.is_file() else None
        if actual_hash != item["sha256"]:
            raise ContractError(f"input_image_sha256_mismatch:{image_id}")
        metadata = read_capture_metadata(source_path)
        view_dir = bundle_root / "artifacts" / "views" / image_id
        extension = ".jpg" if metadata["format"] == "JPEG" else ".png"
        archived_path = view_dir / f"original{extension}"
        normalized_path = view_dir / "normalized.png"
        view_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, archived_path)
        normalized_width, normalized_height = normalize_image(
            source_path,
            normalized_path,
        )
        quality = image_quality(normalized_path)
        duplicate_of = first_by_hash.get(actual_hash)
        if duplicate_of is None:
            first_by_hash[actual_hash] = image_id
        else:
            warnings.append(f"duplicate_image_content:{image_id}:{duplicate_of}")
        if quality["blur_status"] != "passed":
            warnings.append(f"{image_id}:capture_blur_risk")
        if quality["exposure_status"] != "passed":
            warnings.append(f"{image_id}:capture_exposure_risk")

        orientation = metadata["decoded_orientation"]
        operations = (
            ["exif_orientation_transpose", "convert_rgb", "encode_png"]
            if orientation != 1
            else ["convert_rgb", "encode_png"]
        )
        record = {
            "image_id": image_id,
            "original": file_reference(archived_path, bundle_root),
            "normalized": file_reference(normalized_path, bundle_root),
            "original_width": metadata["width"],
            "original_height": metadata["height"],
            "normalized_width": normalized_width,
            "normalized_height": normalized_height,
            "media_type": metadata["media_type"],
            "decoded_orientation": orientation,
            "exif": metadata["exif"],
            "normalization_operations": operations,
            "capture_quality": quality,
            "duplicate_of": duplicate_of,
        }
        records.append(record)
        runtime_views.append(
            {
                **record,
                "source_path": source_path,
                "normalized_path": normalized_path,
                "sha256": actual_hash,
            }
        )

    payload = make_envelope(
        "capture_manifest.v1",
        request_id,
        requested_images,
        "passed",
        1.0,
        producer,
        {"images": records},
        warnings=warnings,
    )
    return payload, runtime_views
