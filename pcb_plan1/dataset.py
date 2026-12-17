"""Validated, project-isolated preparation of official PCB components and pins.

GT coordinates have a bottom-left origin.  Point and bounding-box conventions
are deliberately separate; no EXIF transpose is ever applied.  This module has
no dependency on torch and never uses nets or validation/test labels to invent
classes.  All validation happens before an output staging directory is made.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
import unicodedata
from typing import Any, Mapping, Sequence

from PIL import Image

SPLITS = ("train", "val", "test")
Y_MODES = ("pixel_index", "continuous")
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CLOCK$", "CONIN$", "CONOUT$"}
_RESERVED.update(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in "123456789¹²³")


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def read_json_strict(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return json.load(stream, parse_constant=_reject_constant,
                         object_pairs_hook=_unique_object)


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _dimensions(width: int, height: int) -> None:
    if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")


def convert_point(point: Mapping[str, Any] | Sequence[float], width: int,
                  height: int, point_y_mode: str) -> tuple[float, float]:
    """Bottom-left point -> top-left point, without clamping out-of-image pins.

    pixel_index: y' = H - 1 - y; continuous: y' = H - y.
    Out-of-image/crop finite pins are preserved and flagged by prepare_dataset.
    """
    _dimensions(width, height)
    if point_y_mode not in Y_MODES:
        raise ValueError(f"point_y_mode must be one of {Y_MODES}")
    if isinstance(point, Mapping):
        if "x" not in point or "y" not in point:
            raise ValueError("Pin point must have x and y")
        x, y = point["x"], point["y"]
    elif isinstance(point, (list, tuple)) and len(point) == 2:
        x, y = point
    else:
        raise ValueError("Pin point must be {x, y} or a two-number sequence")
    x, y = _finite(x, "point.x"), _finite(y, "point.y")
    return x, (height - 1 if point_y_mode == "pixel_index" else height) - y


def convert_bbox(bbox: Sequence[float], width: int, height: int,
                 box_y_mode: str = "continuous") -> tuple[float, float, float, float]:
    """Convert ordered [xmin,ymin,xmax,ymax] to top-left *half-open* xyxy.

    continuous input is an edge-coordinate box: 0 <= xmin < xmax <= W,
    0 <= ymin < ymax <= H.  Its y edges use H-y, not H-1-y.
    pixel_index input explicitly means inclusive endpoint indices.  Its max
    endpoints must be <= W-1/H-1; +1 converts the result to half-open bounds.
    Invalid boxes are rejected, never sorted, clipped, or silently repaired.
    """
    _dimensions(width, height)
    if box_y_mode not in Y_MODES:
        raise ValueError(f"box_y_mode must be one of {Y_MODES}")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must be a four-number xyxy sequence")
    x0, y0, x1, y1 = [_finite(v, "bbox coordinate") for v in bbox]
    if box_y_mode == "continuous":
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"bbox out of bounds or unordered for {width}x{height}: {bbox}")
        return x0, height - y1, x1, height - y0
    if not (0 <= x0 <= x1 <= width - 1 and 0 <= y0 <= y1 <= height - 1):
        raise ValueError(f"Inclusive pixel_index bbox out of bounds/unordered: {bbox}")
    return x0, height - 1 - y1, x1 + 1, height - y0


def _safe_id(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 80:
        raise ValueError("Manifest id must be a nonempty string of at most 80 characters")
    if value in (".", "..") or value.endswith((".", " ")):
        raise ValueError(f"Unsafe filename id: {value!r}")
    if re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', value):
        raise ValueError(f"Unsafe filename id: {value!r}")
    if value.split(".", 1)[0].upper() in _RESERVED:
        raise ValueError(f"Windows reserved filename id: {value!r}")
    return value


def _normal_id(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _relative_source(base: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty relative path")
    candidate = Path(value)
    if candidate.is_absolute() or PureWindowsPath(value).is_absolute() or PureWindowsPath(value).drive:
        raise ValueError(f"{label} must be relative to its manifest, not absolute")
    result = (base / candidate).resolve()
    if not result.is_file():
        raise FileNotFoundError(f"{label} does not exist: {result}")
    return result


def _read_rgb(path: Path, expected_hash: str | None = None) -> tuple[Image.Image, str]:
    # Hash the same bytes that Pillow decodes, not a separate racy file read.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Image changed after validation: {path}")
    with Image.open(io.BytesIO(data)) as original:
        if getattr(original, "n_frames", 1) != 1:
            raise ValueError(f"Multi-frame image is unsupported: {path}")
        original.load()
        if original.mode in ("RGBA", "LA") or "transparency" in original.info:
            rgba = original.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = original.convert("RGB")
        # Dropping orientation metadata prevents a later viewer from applying an
        # EXIF transform that would make these untransformed annotations wrong.
        rgb.info.clear()
    return rgb, digest


def _classes(values: Sequence[str] | None, training_types: set[str]) -> list[str]:
    if values is None:
        result = sorted(training_types)
    else:
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
            raise ValueError("classes must be an explicit list of class-name strings")
        result = list(values)
    if not result or any(not isinstance(v, str) or not v.strip() for v in result):
        raise ValueError("Need nonempty classes, explicitly supplied or inferred from train only")
    if len(set(result)) != len(result):
        raise ValueError("Duplicate class names")
    return result


def _blank_counts() -> dict[str, int]:
    return dict(images=0, components=0, pin_crops=0, usable_pin_crops=0,
                unusable_pin_crops=0, semantic_pins=0, unusable_pins=0,
                geometry_points=0, shared_point_records=0, missing_pin_groups=0,
                explicit_empty_pin_groups=0)


def _make_annotation(sample: dict[str, Any], component_key: str, component: dict[str, Any],
                     pin_group: dict[str, Any] | None, index: int, padding: int,
                     point_y_mode: str, box_y_mode: str) -> dict[str, Any]:
    width, height = sample["size"]
    bbox = convert_bbox(component.get("bbox"), width, height, box_y_mode)
    left = max(0, math.floor(bbox[0]) - padding)
    top = max(0, math.floor(bbox[1]) - padding)
    right = min(width, math.ceil(bbox[2]) + padding)
    bottom = min(height, math.ceil(bbox[3]) + padding)
    crop_id = f"{sample['id']}__c{index:06d}"
    pins, points, seen = [], [], set()
    reasons: set[str] = set()
    if pin_group is None:
        reasons.add("missing_pin_annotations")
    for pin_id, pin in (pin_group or {}).items():
        if not isinstance(pin_id, str) or not pin_id or not isinstance(pin, dict):
            raise ValueError(f"Invalid pin entry in component {component_key!r}")
        x, y = convert_point(pin.get("point"), width, height, point_y_mode)
        local = (x - left, y - top)
        reason = None
        if not (0 <= x < width and 0 <= y < height):
            reason = "outside_image"
        elif not (0 <= local[0] < right - left and 0 <= local[1] < bottom - top):
            reason = "outside_crop"
        usable = reason is None
        if reason:
            reasons.add(reason)
        if usable and local not in seen:
            points.append(list(local))
            seen.add(local)
        pins.append({"pin_id": pin_id, "pinname": pin.get("pinname"),
                     "source_point": pin["point"], "global_point": {"x": x, "y": y},
                     "point": {"x": local[0], "y": local[1]},
                     "usable": usable, "reason": reason})
    return {
        "schema_version": 1, "id": crop_id, "source_id": sample["id"],
        "project_id": sample["project_id"], "split": sample["split"],
        "image": f"pin_crops/{sample['split']}/{crop_id}.png",
        "source_image": f"images/{sample['split']}/{sample['id']}.png",
        "source_image_sha256": sample["sha256"], "component_key": component_key,
        "component_type": component["type"], "name": component.get("name"),
        "value": component.get("value"), "source_bbox": component["bbox"],
        "bbox": list(bbox), "crop_origin": [left, top],
        "crop_size": [right - left, bottom - top],
        "coordinate_system": "top_left", "point_y_mode": point_y_mode,
        "box_y_mode": box_y_mode, "points": points, "pins": pins,
        "usable": not reasons, "unusable_reasons": sorted(reasons),
        "annotation_status": ("missing" if pin_group is None else
                              "explicit_empty" if not pin_group else "present"),
    }


def prepare_dataset(manifest_path: str | Path, output_dir: str | Path, *,
                    point_y_mode: str, box_y_mode: str = "continuous",
                    classes: Sequence[str] | None = None,
                    crop_padding: int = 16) -> dict[str, Any]:
    """Validate everything, then atomically publish detector data and pin crops.

    Manifest: [{id, project_id, split: train|val|test, image, gt}, ...].
    Source paths are relative to the manifest.  The output must not exist.
    Missing pin groups or any out-of-crop pin make the *entire crop* unusable;
    semantic pin records are still saved.  An explicitly empty group is an
    intentional zero-pin example.  Duplicate coordinates only deduplicate the
    geometric `points` targets; `pins` never loses its names or numbers.
    """
    if point_y_mode not in Y_MODES or box_y_mode not in Y_MODES:
        raise ValueError(f"Both y modes must be one of {Y_MODES}; point_y_mode is required")
    if isinstance(crop_padding, bool) or not isinstance(crop_padding, int) or crop_padding < 0:
        raise ValueError("crop_padding must be a nonnegative integer number of pixels")
    manifest_path = Path(manifest_path).resolve()
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite output: {output_dir}")
    raw = read_json_strict(manifest_path)
    if not isinstance(raw, list) or not raw:
        raise ValueError("Manifest must be a nonempty JSON list")

    ids: set[str] = set()
    project_splits: dict[str, str] = {}
    image_splits: dict[str, tuple[str, str]] = {}
    duplicate_images = 0
    samples: list[dict[str, Any]] = []
    training_types: set[str] = set()
    counts = {split: _blank_counts() for split in SPLITS}
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("Every manifest entry must be an object")
        sample_id = _safe_id(row.get("id"))
        norm_id = _normal_id(sample_id)
        if norm_id in ids:
            raise ValueError(f"Duplicate/case-insensitive filename id collision: {sample_id!r}")
        ids.add(norm_id)
        project, split = row.get("project_id"), row.get("split")
        if not isinstance(project, str) or not project.strip() or project != project.strip():
            raise ValueError(f"{sample_id}: project_id must be a nonempty, trimmed string")
        if split not in SPLITS:
            raise ValueError(f"{sample_id}: split must be train, val, or test")
        project_key = _normal_id(project)
        if project_key in project_splits and project_splits[project_key] != split:
            raise ValueError(f"Project split leakage: {project!r} appears in multiple splits")
        project_splits[project_key] = split
        image_path = _relative_source(manifest_path.parent, row.get("image"), "image")
        gt_path = _relative_source(manifest_path.parent, row.get("gt"), "gt")
        rgb, digest = _read_rgb(image_path)
        size = rgb.size
        rgb.close()
        if digest in image_splits:
            previous_split, previous_id = image_splits[digest]
            if previous_split != split:
                raise ValueError(f"Exact image SHA256 split leakage: {previous_id!r} and {sample_id!r}")
            duplicate_images += 1
        else:
            image_splits[digest] = split, sample_id
        gt = read_json_strict(gt_path)
        if not isinstance(gt, dict) or not isinstance(gt.get("components"), dict) or not isinstance(gt.get("pins"), dict):
            raise ValueError(f"{sample_id}: GT must contain components and pins objects")
        components, pins = gt["components"], gt["pins"]
        if any(key not in components for key in pins):
            raise ValueError(f"{sample_id}: pins contains an unknown component key")
        sample = {"id": sample_id, "project_id": project, "split": split,
                  "image_path": image_path, "size": size, "sha256": digest,
                  "annotations": []}
        counts[split]["images"] += 1
        for index, (key, comp) in enumerate(components.items()):
            if not isinstance(key, str) or not key or not isinstance(comp, dict):
                raise ValueError(f"{sample_id}: invalid component entry")
            if not isinstance(comp.get("type"), str) or not comp["type"].strip():
                raise ValueError(f"{sample_id}/{key}: component type must be nonempty")
            if split == "train":
                training_types.add(comp["type"])
            group = pins.get(key)
            if key in pins and not isinstance(group, dict):
                raise ValueError(f"{sample_id}/{key}: pin group must be an object")
            try:
                annotation = _make_annotation(sample, key, comp, group, index,
                                              crop_padding, point_y_mode, box_y_mode)
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{sample_id}/{key}: {error}") from error
            sample["annotations"].append(annotation)
            tally = counts[split]
            tally["components"] += 1
            tally["pin_crops"] += 1
            tally["usable_pin_crops" if annotation["usable"] else "unusable_pin_crops"] += 1
            tally["semantic_pins"] += len(annotation["pins"])
            unusable = sum(not p["usable"] for p in annotation["pins"])
            tally["unusable_pins"] += unusable
            tally["geometry_points"] += len(annotation["points"])
            tally["shared_point_records"] += len(annotation["pins"]) - unusable - len(annotation["points"])
            tally["missing_pin_groups"] += group is None
            tally["explicit_empty_pin_groups"] += group == {}
        samples.append(sample)

    class_names = _classes(classes, training_types)
    class_to_id = {value: index for index, value in enumerate(class_names)}
    for sample in samples:
        for annotation in sample["annotations"]:
            name = annotation["component_type"]
            if name not in class_to_id:
                raise ValueError(f"Unknown class {name!r} in {sample['split']}/{sample['id']}; "
                                 "classes come only from explicit input or train")
            annotation["class_id"] = class_to_id[name]
    report = {
        "schema_version": 1, "manifest": str(manifest_path),
        "output": str(output_dir), "classes": class_names,
        "coordinates": {"input_origin": "bottom_left", "output_origin": "top_left",
                        "point_y_mode": point_y_mode, "box_y_mode": box_y_mode,
                        "output_bbox_semantics": "half_open_xyxy", "exif_transpose": False},
        "crop_padding": crop_padding, "splits": counts,
        "project_count": len(project_splits), "project_isolation_checked": True,
        "exact_image_sha256_cross_split_checked": True,
        "duplicate_images_within_split": duplicate_images,
        "nets_used_for_training": False,
        "unusable_policy": "skip_entire_crop_in_pin_training; retain_all_semantic_pins",
        "sample_hashes": [{"id": s["id"], "split": s["split"],
                           "project_id": s["project_id"], "sha256": s["sha256"]}
                          for s in samples],
    }
    # No files/dirs have been created up to this point.  Invalid data therefore
    # cannot leave a partial data set.  Even later I/O failures clean the stage.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        for category in ("images", "labels", "pin_crops"):
            for split in SPLITS:
                (stage / category / split).mkdir(parents=True)
        with (stage / "pin_annotations.jsonl").open("w", encoding="utf-8", newline="\n") as records:
            for sample in samples:
                rgb, _ = _read_rgb(sample["image_path"], sample["sha256"])
                try:
                    if rgb.size != sample["size"]:
                        raise ValueError(f"Image dimensions changed: {sample['id']}")
                    rgb.save(stage / "images" / sample["split"] / f"{sample['id']}.png")
                    width, height = sample["size"]
                    labels = []
                    for annotation in sample["annotations"]:
                        x0, y0, x1, y1 = annotation["bbox"]
                        labels.append(f"{annotation['class_id']} {(x0+x1)/(2*width):.10g} "
                                      f"{(y0+y1)/(2*height):.10g} {(x1-x0)/width:.10g} "
                                      f"{(y1-y0)/height:.10g}")
                        left, top = annotation["crop_origin"]
                        crop_width, crop_height = annotation["crop_size"]
                        with rgb.crop((left, top, left+crop_width, top+crop_height)) as crop:
                            crop.save(stage / annotation["image"])
                        records.write(json.dumps(annotation, ensure_ascii=False, allow_nan=False) + "\n")
                    label_path = stage / "labels" / sample["split"] / f"{sample['id']}.txt"
                    label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
                finally:
                    rgb.close()
        (stage / "classes.json").write_text(json.dumps(class_names, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        yaml = [f"path: {json.dumps(output_dir.resolve().as_posix(), ensure_ascii=False)}",
                "train: images/train", "val: images/val", "test: images/test",
                f"nc: {len(class_names)}", "names:"]
        yaml.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(class_names))
        (stage / "detector.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        (stage / "prepare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"Output appeared while preparing; refusing overwrite: {output_dir}")
        os.rename(stage, output_dir)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report
