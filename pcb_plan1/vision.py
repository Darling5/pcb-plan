"""Local visual front-end: registered symbols and axis-aligned wire primitives.

This is a transparent baseline, not a trained PCB detector. Template libraries contain
symbol geometry only, never designators, case IDs or test answers.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .io_utils import load_json, require, finite


def read_rgb(path):
    with Image.open(path) as source:
        # Do not apply EXIF transforms: ground-truth pixel coordinates refer to the original raster.
        require(source.width > 0 and source.height > 0, "Empty image")
        return np.asarray(source.convert("RGB"))


def symbol_foreground(rgb):
    rgb = np.asarray(rgb).astype(np.int16)
    dark = (rgb.max(axis=2) < 120) & (rgb.max(axis=2) - rgb.min(axis=2) < 40)
    red = (rgb[:, :, 0] > 110) & (rgb[:, :, 0] - rgb[:, :, 1] > 65) & (rgb[:, :, 0] - rgb[:, :, 2] > 65)
    return (dark | red).astype(np.uint8)


def _point_rotate(point, width, height, turns):
    x, y = point
    for _ in range(turns):
        x, y = height - 1 - y, x
        width, height = height, width
    return [float(x), float(y)]


def _box_rotate(box, width, height, turns):
    x1, y1, x2, y2 = box
    for _ in range(turns):
        x1, y1, x2, y2 = height - y2, x1, height - y1, x2
        width, height = height, width
    return [float(x1), float(y1), float(x2), float(y2)]


def _iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


class TemplateDetector:
    def __init__(self, library_path, threshold=0.90, max_detections=500):
        library_path = Path(library_path).resolve()
        library = load_json(library_path)
        require(library.get("schema") == "symbol-library-v1", "Expected symbol-library-v1")
        require(isinstance(library.get("symbols"), list) and library["symbols"], "Empty symbol library")
        require(finite(threshold) and 0 < threshold <= 1, "Invalid template threshold")
        require(isinstance(max_detections, int) and max_detections > 0, "max_detections must be positive")
        self.threshold, self.max_detections = threshold, max_detections
        self.variants = []
        for symbol in library["symbols"]:
            require(not {"designator", "case_id", "gt"}.intersection(symbol), "Symbol library must not contain instance answers")
            require(isinstance(symbol.get("id"), str) and isinstance(symbol.get("type"), str), "Invalid symbol")
            require(isinstance(symbol.get("pins"), list), "Missing symbol pins")
            base = symbol_foreground(read_rgb(library_path.parent / symbol["image"]))
            height, width = base.shape
            require(base.any() and not base.all(), "Template needs foreground and background")
            bbox = symbol.get("bbox", [0, 0, width, height])
            require(len(bbox) == 4 and all(finite(v) for v in bbox), "Invalid template bbox")
            pin_numbers = set()
            for pin in symbol["pins"]:
                require(isinstance(pin.get("number"), str) and pin["number"] not in pin_numbers, "Duplicate/invalid library pin number")
                require(isinstance(pin.get("name"), str), "Library pin name must be a string")
                require(len(pin.get("point", [])) == 2 and all(finite(v) for v in pin["point"]), "Invalid template pin")
                pin_numbers.add(pin["number"])
            for rotation in symbol.get("rotations", [0]):
                require(rotation in (0, 90, 180, 270), "Only right-angle template rotations supported")
                turns = rotation // 90
                mask = np.ascontiguousarray(np.rot90(base, -turns))
                pins = []
                for pin in symbol["pins"]:
                    item = dict(pin)
                    item["point"] = _point_rotate(pin["point"], width, height, turns)
                    if "direction" in pin:
                        dx, dy = pin["direction"]
                        for _ in range(turns):
                            dx, dy = -dy, dx
                        item["direction"] = [dx, dy]
                    pins.append(item)
                self.variants.append({"mask": mask, "bbox": _box_rotate(bbox, width, height, turns),
                                      "pins": pins, "type": symbol["type"], "symbol_id": symbol["id"],
                                      "name": symbol.get("name"), "rotation": rotation,
                                      "designator_prefix": symbol.get("designator_prefix", "")})

    def __call__(self, rgb):
        foreground = symbol_foreground(rgb)
        height, width = foreground.shape
        proposals = []
        for variant in self.variants:
            th, tw = variant["mask"].shape
            if th > height or tw > width:
                continue
            response = cv2.matchTemplate(foreground.astype(np.float32), variant["mask"].astype(np.float32), cv2.TM_CCOEFF_NORMED)
            response[~np.isfinite(response)] = -1
            # Avoid an unbounded loop on repetitive or adversarial patterns.
            for _ in range(self.max_detections):
                _, confidence, _, location = cv2.minMaxLoc(response)
                if confidence < self.threshold:
                    break
                x, y = location
                item = {k: v for k, v in variant.items() if k not in ("mask", "pins", "bbox")}
                box = variant["bbox"]
                item.update(score=float(confidence), bbox=[x + box[0], y + box[1], x + box[2], y + box[3]], pins=[])
                for pin in variant["pins"]:
                    entry = dict(pin)
                    entry["point"] = [x + pin["point"][0], y + pin["point"][1]]
                    item["pins"].append(entry)
                proposals.append(item)
                rx, ry = max(1, tw // 2), max(1, th // 2)
                response[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1
        selected = []
        for item in sorted(proposals, key=lambda v: (-v["score"], v["bbox"][1], v["bbox"][0])):
            if not any(_iou(item["bbox"], known["bbox"]) > 0.25 for known in selected):
                selected.append(item)
                if len(selected) >= self.max_detections:
                    break
        return sorted(selected, key=lambda v: (v["bbox"][1], v["bbox"][0]))


def _runs(mask):
    if not mask.size:
        return []
    transitions = np.empty(mask.size + 1, dtype=bool)
    transitions[0] = mask[0]
    transitions[-1] = mask[-1]
    np.not_equal(mask[:-1], mask[1:], out=transitions[1:-1])
    edges = np.flatnonzero(transitions)
    return list(zip(edges[::2], edges[1::2]))


def _orientation_segments(mask, horizontal, min_length):
    """Morphological orientation opening, followed by scan-run grouping.

Unlike connected-component bounding boxes, adjacent parallel branches remain separate.
No dilation/closing bridges gaps. Length and width are explicit pixel parameters.
"""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_length, 1) if horizontal else (1, min_length))
    selected = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    array = selected if horizontal else selected.T
    groups = []
    active = []
    for row_index, row in enumerate(array):
        runs = [(int(a), int(b)) for a, b in _runs(row > 0) if b - a >= min_length]
        next_active = []
        used = set()
        for start, end in runs:
            candidates = []
            for index in active:
                item = groups[index]
                if index in used or item["last_row"] != row_index - 1:
                    continue
                overlap = min(end, item["end"]) - max(start, item["start"])
                # Endpoint changes limited to the small variation of stroke caps/dots.
                if overlap >= 0.85 * min(end - start, item["end"] - item["start"]) and abs(start - item["start"]) <= 4 and abs(end - item["end"]) <= 4:
                    candidates.append(index)
            if candidates:
                index = candidates[0]
                item = groups[index]
                item["rows"].append(row_index)
                item["starts"].append(start)
                item["ends"].append(end)
                item["last_row"] = row_index
                used.add(index)
            else:
                index = len(groups)
                groups.append({"rows": [row_index], "starts": [start], "ends": [end],
                               "start": start, "end": end, "last_row": row_index})
            next_active.append(index)
        active = next_active
    output, widths = [], []
    for group in groups:
        center = float(np.median(group["rows"]))
        start, end = float(np.median(group["starts"])), float(np.median(group["ends"])) - 1
        if end - start + 1 < min_length:
            continue
        segment = [[start, center], [end, center]] if horizontal else [[center, start], [center, end]]
        output.append(segment)
        widths.append(len(group["rows"]))
    return output, widths


def wire_mask(rgb, config, components=(), texts=()):
    values = np.asarray(rgb).astype(np.int16)
    mode = config.get("mode", "green")
    if mode == "green":
        # Explicit optional color branch. Never claim all official sheets use this palette.
        margin = int(config.get("color_margin", 40))
        mask = ((values[:, :, 1] > int(config.get("green_min", 85)))
                & (values[:, :, 1] - values[:, :, 0] > margin)
                & (values[:, :, 1] - values[:, :, 2] > margin)).astype(np.uint8)
    elif mode == "monochrome":
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        mask = (gray < int(config.get("gray_threshold", 150))).astype(np.uint8)
        # Only a conservative baseline: masking the whole component can remove ambiguous boundary pixels.
        for item in list(components) + list(texts):
            x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(mask.shape[1], x2), min(mask.shape[0], y2)
            mask[y1:y2, x1:x2] = 0
    else:
        raise ValueError(f"Unsupported wire mask mode: {mode}")
    return mask


def extract_wires(rgb, config, components=(), texts=()):
    mask = wire_mask(rgb, config, components, texts)
    min_length = int(config.get("min_length", 8))
    require(min_length >= 3, "min_length must be at least 3")
    hs, hw = _orientation_segments(mask, True, min_length)
    vs, vw = _orientation_segments(mask, False, min_length)
    segments = hs + vs
    widths = hw + vw
    junctions, evidence = [], []
    for i, horizontal in enumerate(hs):
        hx1, hy = horizontal[0]
        hx2 = horizontal[1][0]
        for j, vertical in enumerate(vs):
            vx, vy1 = vertical[0]
            vy2 = vertical[1][1]
            if not (hx1 <= vx <= hx2 and vy1 <= hy <= vy2):
                continue
            # Endpoints make T joins; only interior X crossings need dot disambiguation here.
            if min(vx - hx1, hx2 - vx, hy - vy1, vy2 - hy) < 3:
                continue
            stroke_h = max(1, hw[i])
            stroke_v = max(1, vw[j])
            radius = max(4, int(math.ceil(max(stroke_h, stroke_v) * 2.5)))
            cx, cy = int(round(vx)), int(round(hy))
            x1, x2 = max(0, cx - radius), min(mask.shape[1], cx + radius + 1)
            y1, y2 = max(0, cy - radius), min(mask.shape[0], cy + radius + 1)
            yy, xx = np.mgrid[y1:y2, x1:x2]
            # A plain + intersection also grows in distance-transform radius.
            # Measure foreground in the quadrants OUTSIDE both normal-width strips instead.
            outside_strips = (np.abs(xx - vx) > stroke_v / 2 + 0.5) & (np.abs(yy - hy) > stroke_h / 2 + 0.5)
            quadrant_area = int((mask[y1:y2, x1:x2].astype(bool) & outside_strips).sum())
            connected_min = int(config.get("dot_quadrant_min", 8))
            decision = True if quadrant_area >= connected_min else (False if quadrant_area == 0 else None)
            if decision is not None:
                junctions.append({"point": [vx, hy], "connected": decision})
            evidence.append({"point": [vx, hy], "quadrant_foreground": quadrant_area,
                             "decision": decision, "method": "local_quadrant_dot_heuristic"})
    report = {"mask_mode": config.get("mode", "green"), "segments": len(segments),
              "junction_evidence": evidence, "foreground_pixels": int(mask.sum()),
              "limitations": ["Axis-aligned baseline only", "Registered stroke scale; not a learned detector",
                              "Small dots or black/white ambiguous crosses can remain unresolved"]}
    return segments, junctions, mask, report


def draw_overlay(rgb, perception, output_path):
    image = Image.fromarray(np.asarray(rgb).copy())
    draw = ImageDraw.Draw(image)
    for cid, item in perception["components"].items():
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(36, 114, 234), width=2)
        # Label goes above the box so it never hides the symbol it names.
        draw.text((x1, max(0, y1 - 11)), cid, fill=(36, 114, 234))
    for group in perception["pins"].values():
        for pin in group.values():
            x, y = pin["point"]["x"], pin["point"]["y"]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(210, 45, 155), width=2)
    for a, b in perception.get("wires", []):
        draw.line([tuple(a), tuple(b)], fill=(235, 134, 22), width=1)
    for entry in perception.get("junctions", []):
        x, y = entry["point"]
        colour = (16, 150, 60) if entry["connected"] else (220, 40, 40)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=colour, width=2)
    image.save(output_path)
