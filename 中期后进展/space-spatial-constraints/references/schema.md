# Spatial Constraints Schema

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

`semantic_depth_vp_structure_frame` is a planned experimental structure-line
payload. It is produced by the independent semantic-depth VP trial and must not
be consumed as final dimensions until the main pipeline explicitly wires it in.

```json
{
  "semantic_depth_vp_structure_frame": {
    "method": "semantic_depth_vp_fitted",
    "default_long_side": 1024,
    "eligible_for_dimensions": true,
    "vanishing_point": {
      "accepted": true,
      "point_native": [114.818553, 155.576214],
      "mean_residual_native_px": 0.437863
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
    "warnings": []
  }
}
```

Eligibility requires all four `left/right × ceiling_wall/floor_wall` lines to
be accepted and a shared VP to be accepted. Future dimension consumers should
still apply stricter per-line quality thresholds; the current 1024 validation
shows `left_floor_wall` is the weakest boundary and should not be treated as
equally reliable by default.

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
