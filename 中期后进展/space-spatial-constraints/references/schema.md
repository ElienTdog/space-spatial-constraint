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
      "detector": "yolo11s.pt"
    }
  ],
  "raw_detection_count": 20,
  "kept_count": 6
}
```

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
  "calibration": {
    "success": true,
    "scale_factor": -1.2,
    "offset": 14.8,
    "mae": 1.1,
    "rmse": 1.4,
    "negative_depth_ratio": 0.02,
    "leave_one_out": []
  },
  "dimensions": {
    "width": 8.9,
    "height": null,
    "visible_depth": 15.9,
    "method": "structure_slice_depth_contour"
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
