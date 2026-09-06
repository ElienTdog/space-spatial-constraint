#!/usr/bin/env python3
"""Build bounded, evidence-linked reconstruction hypotheses for Rhino."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from acquisition_artifacts import make_envelope
from acquisition_contracts import ESTIMATE_CLASS, RHINO_PARAMETER_BOUNDS


WEAK_SCALE_LEVELS = {"L3", "L4", "L5"}
STRONG_SCALE_LEVELS = {"L1", "L2"}


def _finite_positive(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _bounded_value(name: str, value: float) -> float:
    minimum, maximum = RHINO_PARAMETER_BOUNDS[name]
    return float(min(max(value, minimum), maximum))


def _parameter(
    name: str,
    value: float,
    confidence: float,
    source: str,
    evidence_ids: Sequence[str],
    radius: float,
    unit: str = "meter",
) -> Dict[str, Any]:
    hard_minimum, hard_maximum = RHINO_PARAMETER_BOUNDS[name]
    bounded = _bounded_value(name, value)
    minimum = max(hard_minimum, bounded * (1.0 - radius))
    maximum = min(hard_maximum, bounded * (1.0 + radius))
    return {
        "value": round(bounded, 6),
        "unit": unit,
        "minimum": round(minimum, 6),
        "maximum": round(maximum, 6),
        "confidence": round(float(min(max(confidence, 0.0), 1.0)), 6),
        "source": source,
        "source_evidence_ids": list(evidence_ids),
        "uncertainty": {
            "kind": "interval",
            "source": "policy_bound",
            "calibration_status": "provisional",
        },
    }


def _default_parameter(name: str, value: float, unit: str = "meter") -> Dict[str, Any]:
    minimum, maximum = RHINO_PARAMETER_BOUNDS[name]
    return {
        "value": round(float(value), 6),
        "unit": unit,
        "minimum": minimum,
        "maximum": maximum,
        "confidence": 0.0,
        "source": "bounded_default",
        "source_evidence_ids": [],
        "uncertainty": {
            "kind": "policy_range",
            "source": "bounded_default",
            "calibration_status": "not_observed",
        },
    }


def _seed_digest(parameters: Mapping[str, Any], camera_hypothesis_id: str) -> str:
    payload = json.dumps(
        {"camera": camera_hypothesis_id, "parameters": parameters},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _metric_hypothesis(
    legacy_dimensions: Optional[Mapping[str, Any]],
    scale_level: str,
    scale_usable: bool = True,
) -> Optional[Dict[str, Any]]:
    if not isinstance(legacy_dimensions, Mapping):
        return None
    raw_values = {
        "width": _finite_positive(legacy_dimensions.get("width")),
        "height": _finite_positive(legacy_dimensions.get("height")),
        # visible_depth is not the full room depth and must not silently become
        # the Rhino depth parameter.
        "depth": _finite_positive(legacy_dimensions.get("depth")),
    }
    visible_depth = _finite_positive(legacy_dimensions.get("visible_depth"))
    if not any(raw_values.values()) and visible_depth is None:
        return None
    rejected_values = {
        name: value
        for name, value in raw_values.items()
        if value is not None
        and not (
            RHINO_PARAMETER_BOUNDS[name][0]
            <= value
            <= RHINO_PARAMETER_BOUNDS[name][1]
        )
    }
    values = {
        name: (
            value
            if scale_usable and name not in rejected_values
            else None
        )
        for name, value in raw_values.items()
    }
    confidence_cap = 0.45 if scale_level in WEAK_SCALE_LEVELS else 0.85
    radius = 0.50 if scale_level in WEAK_SCALE_LEVELS else 0.10
    intervals = {
        name: {
            "minimum": round(value * (1.0 - radius), 6),
            "maximum": round(value * (1.0 + radius), 6),
            "unit": "meter",
            "source": "policy_bound",
        }
        if value is not None
        else None
        for name, value in values.items()
    }
    usable = any(value is not None for value in values.values())
    return {
        "hypothesis_id": "metric-hypothesis-01",
        "scale_level": scale_level,
        "status": (
            "passed"
            if usable and scale_level in STRONG_SCALE_LEVELS
            else "partial"
            if usable
            else "unavailable"
        ),
        "estimate_class": ESTIMATE_CLASS,
        "values": values,
        "raw_values": raw_values,
        "visible_depth": visible_depth,
        "intervals": intervals,
        "confidence_cap": confidence_cap,
        "source_evidence_ids": ["scale-anchor-evidence", "legacy-dimensions"],
        "scale_usable": scale_usable,
        "rejected_values": rejected_values,
        "warnings": [
            *(
                ["absolute_scale_uses_weak_object_priors"]
                if scale_level in WEAK_SCALE_LEVELS
                else []
            ),
            *(
                ["metric_scale_alignment_unusable"]
                if not scale_usable
                else []
            ),
            *(
                ["visible_depth_not_used_as_full_room_depth"]
                if visible_depth is not None
                else []
            ),
            *(
                f"{name}_outside_rhino_policy_rejected"
                for name in rejected_values
            ),
        ],
    }


def _scale_is_usable(scale_evidence: Optional[Mapping[str, Any]]) -> bool:
    if scale_evidence is None:
        return True
    reports = list(scale_evidence.get("calibration_reports") or [])
    direct_measurement = any(
        item.get("status") == "applied"
        and item.get("source") == "user_measurement"
        for item in scale_evidence.get("anchors", [])
    )
    nondegenerate = any(
        item.get("success") is True
        and isinstance(item.get("scale_factor"), (int, float))
        and math.isfinite(float(item["scale_factor"]))
        and abs(float(item["scale_factor"])) > 1e-6
        and item.get("degenerate_zero_slope") is not True
        for item in reports
    )
    return direct_measurement or nondegenerate


def _route_camera_ids(
    route: Optional[Mapping[str, Any]],
    camera_hypotheses: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    selected = (route or {}).get("selected_pipeline") or {}
    values = [
        str(value)
        for value in selected.get("camera_hypothesis_ids", [])
        if value
    ]
    available = {
        str(item.get("camera_hypothesis_id"))
        for item in camera_hypotheses.values()
    }
    # V2 route candidates are not necessarily the primary-by-view cameras.
    # Keep their IDs because the downstream adapter resolves them from camera
    # evidence, then fall back to the primary set when no ranked ID exists.
    if values:
        return values
    return sorted(value for value in available if value and value != "None")


def _relative_ratio_width(
    relative_dimensions: Mapping[str, Any],
) -> Optional[float]:
    width = _finite_positive(relative_dimensions.get("width"))
    height = _finite_positive(relative_dimensions.get("height"))
    if width is None or height is None:
        return None
    return width / height


def _layout_seed_contexts(
    layout_hypotheses: Optional[Mapping[str, Any]],
    cross_sections: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    sections_by_layout: Dict[str, list[Mapping[str, Any]]] = {}
    for section in (cross_sections or {}).get("cross_sections", []):
        sections_by_layout.setdefault(
            str(section.get("layout_hypothesis_id")),
            [],
        ).append(section)
    output = []
    for hypothesis in (layout_hypotheses or {}).get("hypotheses", []):
        hypothesis_id = str(hypothesis.get("hypothesis_id") or "")
        sections = sections_by_layout.get(hypothesis_id, [])
        ratios = [
            float(section["local_width"]) / float(section["local_height"])
            for section in sections
            if _finite_positive(section.get("local_width")) is not None
            and _finite_positive(section.get("local_height")) is not None
        ]
        output.append(
            {
                "layout_hypothesis_id": hypothesis_id,
                "camera_hypothesis_ids": [
                    str(value)
                    for value in hypothesis.get(
                        "camera_hypothesis_ids",
                        [],
                    )
                ],
                "geometry_type": hypothesis.get("geometry_type"),
                "relative_width_height_ratio": (
                    float(sorted(ratios)[len(ratios) // 2])
                    if ratios
                    else None
                ),
                "cross_section_ids": [
                    str(item.get("cross_section_id"))
                    for item in sections
                    if item.get("cross_section_id")
                ],
                "supporting_evidence_ids": [
                    hypothesis_id,
                    *[
                        str(value)
                        for value in hypothesis.get("plane_node_ids", [])
                    ],
                    *[
                        str(item.get("cross_section_id"))
                        for item in sections
                        if item.get("cross_section_id")
                    ],
                ],
                "confidence": float(
                    hypothesis.get("confidence") or 0.0
                ),
            }
        )
    return output


def build_reconstruction_seed_evidence(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    camera_hypotheses: Mapping[str, Mapping[str, Any]],
    relative_dimensions: Mapping[str, Any],
    legacy_dimensions: Optional[Mapping[str, Any]],
    scale_level: str,
    scale_confidence: Optional[float],
    maximum_seeds: int,
    observed_components: Sequence[str],
    route: Optional[Mapping[str, Any]] = None,
    layout_hypotheses: Optional[Mapping[str, Any]] = None,
    cross_sections: Optional[Mapping[str, Any]] = None,
    scale_evidence: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    metric = _metric_hypothesis(
        legacy_dimensions,
        scale_level,
        _scale_is_usable(scale_evidence),
    )
    camera_values = list(camera_hypotheses.values())
    if not camera_values:
        return make_envelope(
            "reconstruction_seed.v1",
            request_id,
            images,
            "unavailable",
            None,
            producer,
            {
                "estimate_class": ESTIMATE_CLASS,
                "model_class": "EstimateOnly",
                "relative_geometry": dict(relative_dimensions),
                "metric_hypotheses": [metric] if metric else [],
                "seeds": [],
                "selected_pipeline": (
                    ((route or {}).get("selected_pipeline") or {}).get(
                        "pipeline_id",
                        "P0",
                    )
                ),
                "pipeline_route_id": (route or {}).get("artifact_id"),
            },
            failure_reasons=["camera_hypothesis_unavailable"],
        )

    metric_values = metric["values"] if metric else {}
    metric_complete = (
        scale_level in STRONG_SCALE_LEVELS
        and metric is not None
        and all(
            metric_values.get(name) is not None
            for name in ("width", "height", "depth")
        )
    )
    selected_pipeline_id = (
        ((route or {}).get("selected_pipeline") or {}).get("pipeline_id")
        or ("P2" if metric_complete else "P0")
    )
    base_width = (
        metric_values.get("width")
        if metric_values.get("width") is not None
        else 10.0
    )
    base_height = (
        metric_values.get("height")
        if metric_values.get("height") is not None
        else 4.0
    )
    base_depth = (
        metric_values.get("depth")
        if metric_values.get("depth") is not None
        else 24.0
    )
    relative_width_ratio = _relative_ratio_width(relative_dimensions)
    layout_contexts = _layout_seed_contexts(
        layout_hypotheses,
        cross_sections,
    )
    if relative_width_ratio is None:
        relative_width_ratio = next(
            (
                float(item["relative_width_height_ratio"])
                for item in layout_contexts
                if item["relative_width_height_ratio"] is not None
            ),
            None,
        )
    if (
        metric_values.get("width") is None
        and relative_width_ratio is not None
    ):
        base_width = base_height * relative_width_ratio
    evidence_confidence = (
        min(
            float(metric["confidence_cap"]),
            float(scale_confidence)
            if scale_confidence is not None
            else float(metric["confidence_cap"]),
        )
        if metric and any(value is not None for value in metric_values.values())
        else 0.0
    )
    source = (
        "weak_metric_hypothesis"
        if metric
        and any(value is not None for value in metric_values.values())
        and scale_level in WEAK_SCALE_LEVELS
        else "metric_evidence"
        if metric and any(value is not None for value in metric_values.values())
        else "relative_geometry_scaled_by_bounded_default"
        if relative_width_ratio is not None
        else "bounded_default"
    )
    evidence_ids = (
        metric["source_evidence_ids"]
        if metric and any(value is not None for value in metric_values.values())
        else list(
            (relative_dimensions.get("source_evidence_ids") or {}).get(
                "width",
                [],
            )
        )
    )
    radius = 0.30 if scale_level not in STRONG_SCALE_LEVELS else 0.10
    factors = [1.0, 0.82, 1.18]
    labels = ["central", "narrow", "wide"]
    seeds: List[Dict[str, Any]] = []
    seen = set()
    camera_ids = _route_camera_ids(route, camera_hypotheses)
    for index, (factor, label) in enumerate(zip(factors, labels)):
        if len(seeds) >= maximum_seeds:
            break
        layout_context = (
            layout_contexts[index % len(layout_contexts)]
            if layout_contexts
            else None
        )
        layout_camera_ids = [
            value
            for value in (
                (layout_context or {}).get(
                    "camera_hypothesis_ids",
                    [],
                )
            )
            if value in camera_ids
        ]
        camera_id = (
            layout_camera_ids[0]
            if layout_camera_ids
            else camera_ids[index % len(camera_ids)]
        )
        seed_evidence_ids = sorted(
            set(
                [
                    *evidence_ids,
                    *(
                        (layout_context or {}).get(
                            "supporting_evidence_ids",
                            [],
                        )
                    ),
                ]
            )
        )
        parameters = {
            "width": _parameter(
                "width",
                base_width * factor,
                evidence_confidence,
                source,
                seed_evidence_ids,
                radius,
            )
            if metric_values.get("width") is not None
            else _parameter(
                "width",
                base_width * factor,
                0.15,
                "relative_geometry_scaled_by_bounded_default",
                seed_evidence_ids,
                0.30,
            )
            if relative_width_ratio is not None
            else _default_parameter("width", base_width * factor),
            "height": _parameter(
                "height",
                base_height,
                evidence_confidence,
                source,
                seed_evidence_ids,
                radius,
            )
            if metric_values.get("height") is not None
            else _default_parameter("height", base_height),
            "depth": _parameter(
                "depth",
                base_depth / factor,
                evidence_confidence * 0.75,
                source,
                seed_evidence_ids,
                radius,
            )
            if metric_values.get("depth") is not None
            else _default_parameter("depth", base_depth / factor),
            "near_y": _default_parameter("near_y", 0.5),
            "beam_drop": _default_parameter("beam_drop", 0.55),
            "beam_depth": _default_parameter("beam_depth", 0.55),
            "beam_count": _default_parameter("beam_count", 5.0, unit="count"),
        }
        digest = _seed_digest(parameters, camera_id)
        if digest in seen:
            continue
        seen.add(digest)
        seed_status = (
            "passed"
            if metric_complete
            else "partial"
        )
        seeds.append(
            {
                "seed_id": f"seed-{len(seeds) + 1:02d}",
                "rank": len(seeds) + 1,
                "hypothesis_label": (
                    f"{label}:{layout_context['layout_hypothesis_id']}"
                    if layout_context
                    else label
                ),
                "parameter_digest": digest,
                "camera_hypothesis_id": camera_id,
                "pipeline_id": selected_pipeline_id,
                "parameters": parameters,
                "allowed_components": sorted(set(observed_components)),
                "supporting_evidence_ids": seed_evidence_ids,
                "rejected_evidence_ids": [],
                "layout_hypothesis_id": (
                    (layout_context or {}).get("layout_hypothesis_id")
                ),
                "cross_section_ids": list(
                    (layout_context or {}).get("cross_section_ids", [])
                ),
                "geometry_type": (
                    (layout_context or {}).get("geometry_type")
                ),
                "seed_confidence": round(evidence_confidence, 6),
                "status": seed_status,
                "warnings": (
                    ["absolute_scale_not_observed"]
                    if scale_level not in STRONG_SCALE_LEVELS
                    else []
                ),
            }
        )

    status = (
        "passed"
        if seeds and all(seed["status"] == "passed" for seed in seeds)
        else "partial"
        if seeds
        else "unavailable"
    )
    failures = [] if seeds else ["no_reconstruction_seed"]
    return make_envelope(
        "reconstruction_seed.v1",
        request_id,
        images,
        status,
        round(max((seed["seed_confidence"] for seed in seeds), default=0.0), 6)
        if seeds
        else None,
        producer,
        {
            "estimate_class": ESTIMATE_CLASS,
            "model_class": (
                "DimensionedModel"
                if (
                    metric_complete
                    and status == "passed"
                )
                else "EstimateOnly"
            ),
            "relative_geometry": dict(relative_dimensions),
            "metric_hypotheses": [metric] if metric else [],
            "seeds": seeds,
            "selected_pipeline": selected_pipeline_id,
            "pipeline_route_id": (route or {}).get("artifact_id"),
            "layout_hypotheses_used": [
                item["layout_hypothesis_id"]
                for item in layout_contexts
            ],
            "recommended_search_radius_ratio": (
                ((route or {}).get("selected_pipeline") or {}).get(
                    "recommended_search_radius_ratio",
                    0.10 if status == "passed" else 0.30,
                )
            ),
        },
        warnings=[] if status == "passed" else ["absolute_scale_not_observed"],
        failure_reasons=failures,
    )
