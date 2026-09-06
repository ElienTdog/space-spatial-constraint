#!/usr/bin/env python3
"""Camera hypotheses for arbitrary single and multi-view captures."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acquisition_artifacts import make_envelope, sha256_file
from acquisition_contracts import ContractError


def _finite_positive(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def intrinsic_matrix(hypothesis: Mapping[str, Any]) -> np.ndarray:
    intrinsics = hypothesis["intrinsics"]
    return np.asarray(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def assumed_fov_intrinsics(
    width: int,
    height: int,
    fov_degrees: float,
) -> Dict[str, Any]:
    focal = width / (2.0 * math.tan(math.radians(fov_degrees) / 2.0))
    return {
        "fx": float(focal),
        "fy": float(focal),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "source": "assumed_fov",
        "fov_degrees": float(fov_degrees),
        "confidence": 0.30,
    }


def exif_intrinsics(
    exif: Mapping[str, Any],
    width: int,
    height: int,
) -> Optional[Dict[str, Any]]:
    equivalent = _finite_positive(exif.get("FocalLengthIn35mmFilm"))
    if equivalent is not None:
        focal = width * equivalent / 36.0
        return {
            "fx": float(focal),
            "fy": float(focal),
            "cx": width / 2.0,
            "cy": height / 2.0,
            "source": "exif_35mm_equivalent",
            "focal_length_35mm": equivalent,
            "confidence": 0.65,
        }

    focal_mm = _finite_positive(exif.get("FocalLength"))
    resolution = _finite_positive(exif.get("FocalPlaneXResolution"))
    unit_code = exif.get("FocalPlaneResolutionUnit")
    unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(unit_code)
    if focal_mm is None or resolution is None or unit_mm is None:
        return None
    sensor_width_mm = width / resolution * unit_mm
    if not 1.0 <= sensor_width_mm <= 100.0:
        return None
    focal_px = focal_mm / sensor_width_mm * width
    return {
        "fx": float(focal_px),
        "fy": float(focal_px),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "source": "exif_focal_plane_resolution",
        "focal_length_mm": focal_mm,
        "sensor_width_mm": float(sensor_width_mm),
        "confidence": 0.75,
    }


def load_calibration_profile(
    file_spec: Optional[Mapping[str, str]],
) -> Optional[Dict[str, Any]]:
    if file_spec is None:
        return None
    path = Path(file_spec["path"])
    if not path.is_file():
        raise ContractError(f"camera_calibration_file_not_found:{path}")
    actual = sha256_file(path)
    if file_spec.get("sha256") and actual != file_spec["sha256"]:
        raise ContractError("camera_calibration_sha256_mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "camera_calibration_profile.v1":
        raise ContractError("camera_calibration_profile_invalid")
    return value


def _profile_for_view(
    profile: Optional[Mapping[str, Any]],
    view: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    if profile is None:
        return None
    candidates = profile.get("profiles")
    if not isinstance(candidates, list):
        candidates = [profile]
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        image_id = item.get("image_id")
        model = item.get("camera_model")
        exif_model = view.get("exif", {}).get("Model")
        if image_id not in (None, view["image_id"]):
            continue
        if model not in (None, exif_model):
            continue
        intrinsics = item.get("intrinsics")
        if not isinstance(intrinsics, Mapping):
            continue
        values = {
            key: _finite_positive(intrinsics.get(key))
            for key in ("fx", "fy")
        }
        cx = intrinsics.get("cx")
        cy = intrinsics.get("cy")
        if (
            values["fx"] is None
            or values["fy"] is None
            or not isinstance(cx, (int, float))
            or not isinstance(cy, (int, float))
        ):
            continue
        return {
            "fx": float(values["fx"]),
            "fy": float(values["fy"]),
            "cx": float(cx),
            "cy": float(cy),
            "source": "calibration_profile",
            "confidence": 0.95,
            "distortion": item.get(
                "distortion",
                {"model": "none", "coefficients": [], "source": "calibration_profile"},
            ),
        }
    return None


def estimate_focal_from_orthogonal_vps(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Optional[Dict[str, Any]]:
    if len(points) < 2:
        return None
    center = np.asarray([width / 2.0, height / 2.0], dtype=np.float64)
    estimates = []
    for first_index in range(len(points)):
        for second_index in range(first_index + 1, len(points)):
            first = np.asarray(points[first_index], dtype=np.float64) - center
            second = np.asarray(points[second_index], dtype=np.float64) - center
            focal_squared = -float(first @ second)
            if focal_squared > 1.0 and math.isfinite(focal_squared):
                estimates.append(math.sqrt(focal_squared))
    if not estimates:
        return None
    focal = float(np.median(estimates))
    relative_spread = (
        float(np.std(estimates) / max(np.mean(estimates), 1e-8))
        if len(estimates) > 1
        else 0.5
    )
    if not 0.2 * width <= focal <= 5.0 * width:
        return None
    return {
        "fx": focal,
        "fy": focal,
        "cx": center[0],
        "cy": center[1],
        "source": "orthogonal_vp_fit",
        "confidence": float(np.clip(0.75 - 0.5 * relative_spread, 0.35, 0.75)),
        "focal_estimate_count": len(estimates),
        "relative_spread": relative_spread,
    }


def camera_rotation_from_vps(
    points: Sequence[Sequence[float]],
    intrinsics: Mapping[str, Any],
) -> Optional[List[List[float]]]:
    if len(points) < 3:
        return None
    inverse = np.linalg.inv(
        np.asarray(
            [
                [intrinsics["fx"], 0.0, intrinsics["cx"]],
                [0.0, intrinsics["fy"], intrinsics["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    directions = []
    for point in points[:3]:
        direction = inverse @ np.asarray([point[0], point[1], 1.0])
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        directions.append(direction)
    matrix = np.column_stack(directions)
    u, _, vh = np.linalg.svd(matrix)
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    return [[round(float(value), 10) for value in row] for row in rotation]


def build_camera_evidence(
    views: Iterable[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    assumed_fov_degrees: float,
    calibration_profile: Optional[Mapping[str, Any]] = None,
    vanishing_frames: Optional[Mapping[str, Mapping[str, Any]]] = None,
    multiview: Optional[Mapping[str, Any]] = None,
    bounded_fov_candidates: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    primary_by_view: Dict[str, Dict[str, Any]] = {}
    statuses: List[str] = []
    all_views = list(views)
    vp_by_view = vanishing_frames or {}

    for view in all_views:
        width = int(view["normalized_width"])
        height = int(view["normalized_height"])
        candidates: List[Dict[str, Any]] = []
        calibrated = _profile_for_view(calibration_profile, view)
        if calibrated is not None:
            distortion = calibrated.pop("distortion")
            candidates.append(
                {
                    "camera_hypothesis_id": f"{view['image_id']}-camera-calibrated",
                    "rank": 1,
                    "projection": "perspective",
                    "image_width": width,
                    "image_height": height,
                    "intrinsics": calibrated,
                    "distortion": distortion,
                    "orientation": {
                        "rotation_camera_from_acquisition": None,
                        "source": "pending_multiview_or_vp",
                        "confidence": None,
                    },
                    "status": "passed",
                    "warnings": [],
                }
            )
        exif_value = exif_intrinsics(view.get("exif", {}), width, height)
        if exif_value is not None:
            candidates.append(
                {
                    "camera_hypothesis_id": f"{view['image_id']}-camera-exif",
                    "rank": len(candidates) + 1,
                    "projection": "perspective",
                    "image_width": width,
                    "image_height": height,
                    "intrinsics": exif_value,
                    "distortion": {
                        "model": "none",
                        "coefficients": [],
                        "source": "unavailable",
                    },
                    "orientation": {
                        "rotation_camera_from_acquisition": None,
                        "source": "pending_multiview_or_vp",
                        "confidence": None,
                    },
                    "status": "partial",
                    "warnings": ["lens_distortion_unavailable"],
                }
            )

        frame = vp_by_view.get(str(view["image_id"]), {})
        vp_points = [
            item["point_px"]
            for item in frame.get("vanishing_points", [])
            if item.get("status") == "passed"
        ]
        vp_intrinsics = estimate_focal_from_orthogonal_vps(vp_points, width, height)
        if vp_intrinsics is not None:
            candidates.append(
                {
                    "camera_hypothesis_id": f"{view['image_id']}-camera-vp",
                    "rank": len(candidates) + 1,
                    "projection": "perspective",
                    "image_width": width,
                    "image_height": height,
                    "intrinsics": vp_intrinsics,
                    "distortion": {
                        "model": "none",
                        "coefficients": [],
                        "source": "unavailable",
                    },
                    "orientation": {
                        "rotation_camera_from_acquisition": camera_rotation_from_vps(
                            vp_points,
                            vp_intrinsics,
                        ),
                        "source": "orthogonal_vp_fit",
                        "confidence": vp_intrinsics["confidence"],
                    },
                    "status": "partial",
                    "warnings": ["lens_distortion_unavailable"],
                }
            )

        fov_values = sorted(
            {
                float(value)
                for value in (
                    bounded_fov_candidates
                    or [assumed_fov_degrees]
                )
            }
            | {float(assumed_fov_degrees)},
            key=lambda value: (abs(value - assumed_fov_degrees), value),
        )
        for fov_value in fov_values:
            hypothesis_id = (
                f"{view['image_id']}-camera-assumed-fov"
                if abs(fov_value - assumed_fov_degrees) <= 1e-9
                else f"{view['image_id']}-camera-fov-{fov_value:g}"
            )
            candidates.append({
                "camera_hypothesis_id": hypothesis_id,
                "rank": len(candidates) + 1,
                "projection": "perspective",
                "image_width": width,
                "image_height": height,
                "intrinsics": assumed_fov_intrinsics(
                    width,
                    height,
                    fov_value,
                ),
                "distortion": {
                    "model": "none",
                    "coefficients": [],
                    "source": "assumed",
                },
                "orientation": {
                    "rotation_camera_from_acquisition": None,
                    "source": "unavailable",
                    "confidence": None,
                },
                "status": "partial",
                "warnings": [
                    "horizontal_fov_assumed",
                    "bounded_fov_hypothesis",
                    "lens_distortion_assumed_none",
                ],
            })
        for rank, candidate in enumerate(candidates, 1):
            candidate["rank"] = rank
        primary = candidates[0]
        primary_by_view[str(view["image_id"])] = primary
        statuses.append(str(primary["status"]))
        records.append(
            {
                "image_id": view["image_id"],
                "camera_hypotheses": candidates,
                "selected_camera_hypothesis_id": primary["camera_hypothesis_id"],
                "T_acquisition_from_camera": None,
            }
        )

    if multiview:
        poses = multiview.get("camera_poses") or {}
        for record in records:
            pose = poses.get(record["image_id"])
            if pose is not None:
                record["T_acquisition_from_camera"] = pose

    status = "passed" if statuses and all(item == "passed" for item in statuses) else "partial"
    confidence = min(
        float(primary["intrinsics"]["confidence"])
        for primary in primary_by_view.values()
    )
    payload = make_envelope(
        "camera_evidence.v1",
        request_id,
        all_views,
        status,
        confidence,
        producer,
        {
            "coordinate_system": {
                "name": "acquisition_frame",
                "x_axis": "right",
                "y_axis": "longitudinal_forward",
                "z_axis": "gravity_up",
                "unit": "relative",
                "is_rhino_world": False,
            },
            "views": records,
            "multiview": dict(multiview) if multiview else {
                "status": "unavailable",
                "failure_reasons": ["multiview_not_evaluated"],
            },
        },
        warnings=[] if status == "passed" else ["camera_calibration_incomplete"],
    )
    return payload, primary_by_view
