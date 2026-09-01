#!/usr/bin/env python3
"""Convert a real spatial constraints artifact into a Rhino draft skeleton."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple


SCHEMA_VERSION = "rhino_modeling_skill_mvp.v1"
DEPTH_WARNING = "visible_depth_unavailable_no_floor_depth_claimed"


def _read_png_size(path: Path) -> Tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or not header.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Cannot read image size without PIL for non-PNG image: {path}")
    return struct.unpack(">II", header[16:24])


def read_image_size(path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as image:
            return int(image.size[0]), int(image.size[1])
    except ImportError:
        return _read_png_size(path)


def load_constraints(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("constraints JSON must be an object")
    if data.get("success") is not True:
        raise ValueError("constraints.success must be true")
    if not isinstance(data.get("dimensions"), dict):
        raise ValueError("constraints.dimensions must be present")
    return data


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def normalize_anchor(anchor: Mapping[str, Any], index: int) -> Dict[str, Any]:
    bbox = anchor.get("bbox") if isinstance(anchor.get("bbox"), list) else None
    coords = anchor.get("coords") if isinstance(anchor.get("coords"), list) else None
    return {
        "id": anchor.get("name") or f"anchor_{index + 1}",
        "label": anchor.get("name_en") or anchor.get("class") or anchor.get("name") or "anchor",
        "source": anchor.get("source"),
        "bbox_px": bbox,
        "coords_px": coords,
        "real_height_m": _float_or_none(anchor.get("real_height")),
        "distance_m": _float_or_none(anchor.get("distance")),
        "detector": anchor.get("detector"),
    }


def build_spec(image_path: Path, constraints_path: Path, constraints: Mapping[str, Any], image_size: Tuple[int, int]) -> Dict[str, Any]:
    dimensions = dict(constraints.get("dimensions") or {})
    warnings = list(constraints.get("warnings") or [])
    visible_depth = _float_or_none(dimensions.get("visible_depth"))
    if visible_depth is None or visible_depth <= 0:
        warnings.append(DEPTH_WARNING)

    width = _float_or_none(dimensions.get("width"))
    height = _float_or_none(dimensions.get("height"))
    anchors = [
        normalize_anchor(anchor, index)
        for index, anchor in enumerate(constraints.get("references_used") or [])
        if isinstance(anchor, Mapping)
    ]

    model_elements: List[Dict[str, Any]] = [
        {
            "type": "floor_plate",
            "status": "draft_width_only" if not visible_depth or visible_depth <= 0 else "draft_measured_rectangle",
            "width_m": width,
            "visible_depth_m": visible_depth,
            "geometry_rule": "draw_rectangle_only_when_visible_depth_is_positive",
            "evidence": "constraints.dimensions",
        },
        {
            "type": "main_axis",
            "status": "draft",
            "length_m": visible_depth if visible_depth and visible_depth > 0 else None,
            "evidence": "constraints.dimensions.visible_depth",
        },
        {
            "type": "height_marker",
            "status": "draft",
            "height_m": height,
            "evidence": "constraints.dimensions.height",
        },
        {
            "type": "anchor_markers",
            "status": "draft",
            "count": len(anchors),
            "evidence": "constraints.references_used",
        },
        {
            "type": "evidence_text",
            "status": "draft",
            "text": "Generated from a real constraints artifact; not surveyed BIM ground truth.",
            "evidence": "source paths and warnings",
        },
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "source_image": str(image_path.resolve()),
        "source_constraints": str(constraints_path.resolve()),
        "image_size_px": {"width": image_size[0], "height": image_size[1]},
        "space_type": constraints.get("space_type"),
        "units": "meters",
        "dimensions": dimensions,
        "warnings": warnings,
        "anchors": anchors,
        "model_elements": model_elements,
        "layers": [
            "00_context",
            "10_floor_plate",
            "20_main_axis",
            "30_height",
            "40_anchors",
            "90_evidence",
        ],
        "rhino_notes": [
            "This is an editable draft skeleton for Rhino modeling.",
            "Do not treat the output as surveyed BIM or complete corridor length.",
            "When visible_depth is zero, the script avoids claiming a measured floor depth.",
        ],
    }


def rhino_script_text(spec: Mapping[str, Any]) -> str:
    dims = spec.get("dimensions") if isinstance(spec.get("dimensions"), Mapping) else {}
    anchors = spec.get("anchors") if isinstance(spec.get("anchors"), list) else []
    width = _float_or_none(dims.get("width")) or 0.0
    height = _float_or_none(dims.get("height")) or 0.0
    visible_depth = _float_or_none(dims.get("visible_depth")) or 0.0
    source_image = str(spec.get("source_image") or "")
    source_constraints = str(spec.get("source_constraints") or "")
    warnings = spec.get("warnings") if isinstance(spec.get("warnings"), list) else []

    anchor_rows = []
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, Mapping):
            continue
        label = str(anchor.get("label") or anchor.get("id") or f"anchor_{index + 1}")
        distance = _float_or_none(anchor.get("distance_m")) or 0.0
        x = -width / 2.0 + (index + 1) * (width / (len(anchors) + 1 if anchors else 1))
        y = distance if visible_depth > 0 else index * 0.6
        anchor_rows.append({"label": label, "x": x, "y": y, "z": 0.0})

    return f'''# Rhino Python draft generated by spatial_constraints_to_rhino_spec.py
# Source image: {source_image}
# Source constraints: {source_constraints}
# This script creates an editable evidence skeleton, not surveyed BIM truth.

import rhinoscriptsyntax as rs

WIDTH_M = {width!r}
HEIGHT_M = {height!r}
VISIBLE_DEPTH_M = {visible_depth!r}
WARNINGS = {warnings!r}
ANCHORS = {anchor_rows!r}


def ensure_layer(name, color=None):
    if not rs.IsLayer(name):
        rs.AddLayer(name, color=color)
    return name


def add_text(text, point, height=0.32, layer="90_evidence"):
    obj = rs.AddText(text, point, height=height)
    if obj:
        rs.ObjectLayer(obj, layer)
    return obj


def main():
    ensure_layer("00_context")
    ensure_layer("10_floor_plate")
    ensure_layer("20_main_axis")
    ensure_layer("30_height")
    ensure_layer("40_anchors")
    ensure_layer("90_evidence")

    half_width = WIDTH_M / 2.0
    if WIDTH_M > 0 and VISIBLE_DEPTH_M > 0:
        floor = rs.AddPolyline([
            (-half_width, 0, 0),
            (half_width, 0, 0),
            (half_width, VISIBLE_DEPTH_M, 0),
            (-half_width, VISIBLE_DEPTH_M, 0),
            (-half_width, 0, 0),
        ])
        rs.ObjectLayer(floor, "10_floor_plate")
    elif WIDTH_M > 0:
        floor_width = rs.AddLine((-half_width, 0, 0), (half_width, 0, 0))
        rs.ObjectLayer(floor_width, "10_floor_plate")
        add_text("visible_depth unavailable: no measured floor rectangle claimed", (-half_width, -0.8, 0))

    if VISIBLE_DEPTH_M > 0:
        axis = rs.AddLine((0, 0, 0), (0, VISIBLE_DEPTH_M, 0))
    else:
        axis = rs.AddLine((0, -1.2, 0), (0, 1.2, 0))
    rs.ObjectLayer(axis, "20_main_axis")

    if HEIGHT_M > 0:
        height_line = rs.AddLine((half_width + 1.0, 0, 0), (half_width + 1.0, 0, HEIGHT_M))
        rs.ObjectLayer(height_line, "30_height")
        add_text("height %.2fm" % HEIGHT_M, (half_width + 1.2, 0, HEIGHT_M / 2.0), layer="30_height")

    for anchor in ANCHORS:
        point = rs.AddPoint((anchor["x"], anchor["y"], anchor["z"]))
        rs.ObjectLayer(point, "40_anchors")
        add_text("anchor: " + anchor["label"], (anchor["x"], anchor["y"] + 0.25, 0), height=0.22, layer="40_anchors")

    add_text("Rhino skill MVP draft skeleton from real spatial constraints artifact", (-half_width, -1.6, 0))
    if WARNINGS:
        add_text("warnings: " + ", ".join(WARNINGS), (-half_width, -2.1, 0), height=0.22)


if __name__ == "__main__":
    main()
'''


def report_text(spec: Mapping[str, Any]) -> str:
    dims = spec.get("dimensions") if isinstance(spec.get("dimensions"), Mapping) else {}
    image_size = spec.get("image_size_px") if isinstance(spec.get("image_size_px"), Mapping) else {}
    warnings = spec.get("warnings") if isinstance(spec.get("warnings"), list) else []
    anchors = spec.get("anchors") if isinstance(spec.get("anchors"), list) else []
    elements = spec.get("model_elements") if isinstance(spec.get("model_elements"), list) else []
    warning_lines = "\n".join(f"- `{warning}`" for warning in warnings) or "- 无"
    element_lines = "\n".join(f"- `{element.get('type')}`: {element.get('status')}" for element in elements if isinstance(element, Mapping))

    return f"""# Rhino 建模 Skill MVP 证据报告

## 输入证据

- 真实图片：`{spec.get('source_image')}`
- 图片尺寸：`{image_size.get('width')} x {image_size.get('height')} px`
- 真实 constraints artifact：`{spec.get('source_constraints')}`
- 空间类型：`{spec.get('space_type')}`

## 采用字段

- 宽度估计：`{dims.get('width')}` m
- 高度估计：`{dims.get('height')}` m
- 可见深度：`{dims.get('visible_depth')}` m
- 尺寸方法：`{dims.get('method')}`
- 采用锚点数：`{len(anchors)}`

## Rhino 草模元素

{element_lines}

## Warnings

{warning_lines}

## 解释边界

这个报告对应 Rhino 转换阶段：它把输入的空间约束 artifact 转成 Rhino 可编辑草模规格和 Rhino Python 草案。
如果该 artifact 来自 `scripts/image_to_rhino_skill_mvp.py`，模型运行证据应查看同一输出目录的 `auto_run/`；Rhino 转换阶段本身不重新运行 Depth Anything、YOLO、semantic segmentation 或 Rhino 本体。
无论 artifact 来自新跑还是既有结果，本 MVP 都不宣称输出是测绘真值。
其中 `visible_depth=0.0` 表示当前 artifact 没有可靠可见深度，脚本不会伪造地面矩形深度；用户需要在 Rhino 里结合人工测量或更多视角继续校正。
"""


def write_outputs(spec: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "spatial_model_spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "create_rhino_model.py").write_text(rhino_script_text(spec), encoding="utf-8")
    (output_dir / "EVIDENCE_REPORT.md").write_text(report_text(spec), encoding="utf-8")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to the real source image")
    parser.add_argument("--constraints", required=True, help="Path to spatial_constraints.json")
    parser.add_argument("--output-dir", required=True, help="Directory for generated Rhino MVP files")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    image_path = Path(args.image)
    constraints_path = Path(args.constraints)
    output_dir = Path(args.output_dir)

    try:
        if not image_path.exists():
            raise FileNotFoundError(f"image not found: {image_path}")
        if not constraints_path.exists():
            raise FileNotFoundError(f"constraints not found: {constraints_path}")
        image_size = read_image_size(image_path)
        constraints = load_constraints(constraints_path)
        spec = build_spec(image_path, constraints_path, constraints, image_size)
        write_outputs(spec, output_dir)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote Rhino MVP outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
