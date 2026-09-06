# Spatial Constraints Schema

> Compatibility schema: this document describes the historical single-image
> `spatial_constraints.json`. New consumers should enter through
> `spatial_acquisition_manifest.v1`; see
> [spatial_acquisition_contract_v1.md](spatial_acquisition_contract_v1.md).
> The legacy object is preserved under each bundle's `legacy/views/` and no
> existing field is removed.

V2 non-rectangular geometry is not added inside this legacy object. It is
published as the optional manifest extensions
`spatial_layout_hypotheses.v2.json` and
`cross_section_evidence.v2.json`, preserving this schema byte-for-byte for old
consumers.

Pipeline selection is published separately as the optional,
content-addressed extensions `observability_report.v1.json` and
`pipeline_route.v1.json`. They select P0-P4 without changing this legacy
single-image object.

The two-stage multimodal workflow adds four parallel extensions:

- `model_spatial_inspection.v1.json` indexes the original/normalized images,
  overlays, deterministic candidates, and evidence artifact IDs for review.
- `model_spatial_assessment.v1.json` records scene, anchor, surface, line, and
  camera judgments made by the multimodal foundation model.
- `model_assessment_verification.v1.json` records which judgments could be
  bound to deterministic evidence and why other suggestions were rejected.
- `semantic_feedback_recomputation.v1.json` records bounded local line
  refinements, selected existing camera hypotheses, accepted surface regions,
  each recomputation stage, and before/after artifact IDs.

The assessment must bind the inspection manifest ID, inspection artifact ID,
input image SHA set, and every evidence artifact it cites. Newly inferred
dimensions use `source=vlm_prior`; they are not user measurements. Model line
coordinates remain search hints until RGB and semantic-contact evidence refits
them.

## Input References

The references file may be a list, or an object with `references` or `kept`.

Minimum reference:

```json
[
  {
    "class": "person",
    "bbox": [293, 145, 308, 163],
    "real_height": 1.7,
    "confidence": 0.9
  }
]
```

Accepted optional fields:

- `name` or `name_en`
- `pixel_height` and `pixel_width`
- `standard_size.height`
- `size_source`
- `quality_score`

If `pixel_height` is missing, it is computed from `bbox[3] - bbox[1]`.

## Automatic Pipeline Artifacts

The automatic pipeline writes:

```json
{
  "depth/depth_raw.npy": "Depth Anything V2 relative depth",
  "depth/depth_vis.png": "Depth visualization",
  "detections/yolo_raw_detections.json": "All YOLO detections before anchor filtering",
  "detections/yolo_detection_boxes.png": "YOLO anchor visualization",
  "references/references_yolo.json": "YOLO detections converted to anchor references",
  "results/spatial_constraints.json": "Final constraints JSON"
}
```

YOLO reference output:

```json
{
  "references": [
    {
      "class": "person",
      "name": "yolo_person_1",
      "bbox": [240, 2450, 660, 3710],
      "pixel_height": 1260,
      "pixel_width": 420,
      "real_height": 1.7,
      "confidence": 0.83,
      "yolo_confidence": 0.98,
      "size_source": "built_in_anchor_standards:person.real_height",
      "detector": "yolo11s.pt",
      "selection_score": 4.32,
      "selection_order": 1
    },
    {
      "class": "sign",
      "detected_class": "airport sign",
      "bbox": [1410, 2095, 2248, 2256],
      "pixel_height": 161,
      "pixel_width": 838,
      "real_height": 0.6,
      "confidence": 0.42,
      "yolo_confidence": 0.60,
      "size_source": "built_in_anchor_standards:airport_sign.real_height",
      "detector": "yolov8s-worldv2.pt",
      "selection_score": 3.81,
      "selection_order": 2,
      "front_facing_check": {
        "accepted": true,
        "reason": "front_facing_sign"
      }
    }
  ],
  "raw_detection_count": 20,
  "kept_count": 5
}
```

In default `curated` mode, `references` is the selected calibration set and should contain at most five anchors. It is not the full detection list. Full model outputs are stored in the raw detections artifact, and real detections that were not selected can appear in `rejected`.

Sign anchors use only `real_height` for distance calibration. Width is not a stable physical standard and must not be used as a scale source unless a user supplies a measured width separately.

## Measurement Hints

`measurement_hints.v1` is optional. Use it only when the user provides real
measured reference data. Natural language should be converted into this JSON
before running the pipeline.

```json
{
  "version": "measurement_hints.v1",
  "measurements": [
    {
      "id": "laser_distance_to_sign",
      "type": "point_distance",
      "value_m": 6.2,
      "uncertainty_m": 0.15,
      "target": {
        "kind": "bbox",
        "bbox": [1410, 2095, 2248, 2256],
        "sample": "center"
      },
      "source": "user_laser_measurement"
    },
    {
      "id": "ceiling_height",
      "type": "space_height",
      "value_m": 2.8,
      "uncertainty_m": 0.05,
      "source": "user_laser_measurement"
    }
  ]
}
```

Supported measurement types:

- `point_distance`: measured camera-to-point or camera-to-bbox distance. The target may be `{"kind": "point", "point": [x, y]}`, `{"kind": "bbox", "bbox": [x1, y1, x2, y2]}`, or `{"kind": "reference", "name": "yolo_person_1"}`.
- `object_height`: measured real height for a target bbox or named reference.
- `object_width`: measured real width for a target bbox or named reference.
- `space_height`: measured room, corridor, or hall height. It updates `dimensions.height` after calibration succeeds.
- `segment_length`: measured real length between two image points. It is checked against calibrated metric depth and reported as consistent or conflicting.

Invalid hints are reported in `measurement_hints_rejected`. Conflicting hints
must produce warnings instead of silently changing the result.

## Output Fields

```json
{
  "success": true,
  "space_type": "airport_corridor",
  "camera_model": {
    "width": 340,
    "height": 206,
    "fx": 266.8,
    "fy": 266.8,
    "cx": 170.0,
    "cy": 103.0,
    "source": "estimated_from_horizontal_fov_65deg",
    "fov_degrees": 65.0
  },
  "references_used": [],
  "references_rejected": [],
  "measurement_hints_used": [],
  "measurement_hints_rejected": [],
  "spatial_frame": {
    "success": true,
    "method": "structure_frame_anchor_aligned",
    "origin_anchor": {
      "name": "yolo_person_1",
      "class": "person",
      "measurement_point": [450, 2800],
      "selection_reason": "person_bottom_center"
    },
    "width_endpoints": {
      "left": {
        "pixel": [120, 2800],
        "xyz_m": [-3.2, 1.1, 6.4],
        "line_id": "line_4"
      },
      "right": {
        "pixel": [2600, 2800],
        "xyz_m": [3.4, 1.0, 6.2],
        "line_id": "line_9"
      }
    },
    "confidence": 0.72,
    "fallback_reasons": []
  },
  "structure_lines_used": [],
  "structure_lines_rejected": [],
  "calibration": {
    "success": true,
    "scale_factor": -1.2,
    "offset": 14.8,
    "mae": 1.1,
    "rmse": 1.4,
    "negative_depth_ratio": 0.02,
    "sources": {
      "yolo_anchor": 3,
      "measurement_hint": 1
    },
    "leave_one_out": []
  },
  "dimensions": {
    "width": 8.9,
    "height": null,
    "visible_depth": 15.9,
    "method": "structure_frame_anchor_aligned"
  },
  "confidence": {
    "width": 0.65,
    "height": 0.2,
    "visible_depth": 0.65
  },
  "warnings": [],
  "failure_reasons": [],
  "manual_review_needed": true,
  "artifacts": {
    "contour_csv": "/path/to/spatial_constraints.contour.csv",
    "depth_raw": "/path/to/depth_raw.npy",
    "yolo_detection_boxes": "/path/to/yolo_detection_boxes.png",
    "references_yolo": "/path/to/references_yolo.json"
  },
  "depth_report": {},
  "yolo_report": {}
}
```

## Experimental Semantic-Depth VP Structure Frame

`semantic_depth_vp_structure_frame` is the experimental structure-line payload
emitted by `extract_spatial_constraints_auto.py` when
`--structure-frame-method auto` or `semantic-depth-vp` is used. It may drive
`dimensions.method = semantic_depth_vp_projective_anchor_slice` only after its quality
gate and person-anchored projective slice both pass. Otherwise it is diagnostic
evidence and the pipeline must keep the legacy/depth fallback dimensions.

```json
{
  "semantic_depth_vp_structure_frame": {
    "method": "semantic_depth_vp_fitted",
    "semantic_long_side": 1024,
    "success": true,
    "eligible_for_dimensions": true,
    "used_for_dimensions": true,
    "vanishing_point": {
      "accepted": true,
      "point": [114.818553, 155.576214],
      "mean_residual_native_px": 0.437863
    },
    "quality_gate": {
      "passed": true,
      "accepted_count": 4,
      "rejected": [],
      "warnings": ["semantic_depth_vp_left_floor_wall_low_support"]
    },
    "lines": [
      {
        "id": "left_ceiling_wall",
        "side": "left",
        "boundary_kind": "ceiling_wall",
        "boundary_material": "opaque_wall",
        "status": "accepted",
        "image_endpoints": [[65.86115, 2156.53026], [1429.22104, 2386.39617]],
        "observed_segments": [],
        "inferred_segments": [],
        "evidence": {
          "semantic_depth_support_score": 35.880321,
          "inlier_count": 341,
          "glass_support_ratio": 0.044068,
          "vp_constrained": true
        }
      }
    ],
    "anchor_slice": {
      "success": true,
      "method": "semantic_depth_vp_projective_anchor_slice",
      "origin_anchor": {
        "name": "yolo_person_5",
        "class": "person",
        "anchor_type": "person",
        "anchor_ground_contact": true,
        "anchor_pixel": [1881.5, 3102.0],
        "anchor_depth_m": 5.474983,
        "selection_reason": "person_bottom_center_ground_contact"
      },
      "slice_plane": {
        "type": "projective_anchor_slice",
        "bottom_edge_source": "image_horizontal_line_through_person_bottom_center",
        "vertical_boundary_source": "image_vertical_lines_through_projective_floor_intersections",
        "intersections_allow_outside_image": true,
        "anchor_depth_m": 5.474983
      },
      "slice_corners_pixel": {
        "left_floor": [-2278.63638, 3102.0],
        "right_floor": [2525.89285, 3102.0],
        "left_ceiling": [-2278.63638, 1752.92069],
        "right_ceiling": [2525.89285, 1452.47532]
      },
      "width_endpoints": {
        "left": {"pixel": [596.7272, 3101.99996], "line_id": "left_floor_wall"},
        "right": {"pixel": [2293.86979, 3101.99996], "line_id": "right_floor_wall"}
      },
      "dimensions": {
        "width": 3.92,
        "height": 3.05,
        "visible_depth": 3.33,
        "method": "semantic_depth_vp_projective_anchor_slice",
        "width_source": "semantic_depth_vp_projective_floor_intersections",
        "height_source": "semantic_depth_vp_projective_floor_ceiling_intersections",
        "visible_depth_source": "fallback_depth_slice_not_full_corridor_length"
      }
    },
    "warnings": []
  }
}
```

Eligibility requires all four `left/right × ceiling_wall/floor_wall` lines to
be accepted, a shared VP to be accepted, and per-line support thresholds to
pass. The current 1024 validation shows `left_floor_wall` is the weakest
boundary; consumers should preserve the low-support warning and avoid reporting
the resulting width as high confidence.

## Failure Behavior

On failure, the output still includes a valid JSON object with:

- `success: false`
- `failure_reasons`
- `warnings`
- `references_rejected`
- `manual_review_needed: true`

Never consume dimensions when `success` is false.

Automatic pipeline failure reasons include:

- `depth_anything_failed`
- `yolo_import_failed`
- `yolo_model_not_found`
- `not_enough_yolo_references`
- `calibration_failed`

Structure-frame warnings include:

- `structure_frame_low_confidence`
- `structure_frame_fallback_to_depth_slice`
- `anchor_not_suitable_for_spatial_frame`
- `left_right_boundary_uncertain`
- `ceiling_floor_boundary_uncertain`

Sign-related rejected reasons include:

- `sign_detector_unavailable`
- `sign_touches_image_edge`
- `sign_aspect_ratio_out_of_range`
- `sign_front_facing_unknown`
- `sign_not_front_facing`
- `sign_too_small_for_calibration`
- `not_selected_by_anchor_curation`
