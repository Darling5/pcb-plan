"""Locate capacitor plate pairs in the schematic's red symbol ink."""
from __future__ import annotations

import math
import statistics

import numpy as np
from scipy.optimize import linear_sum_assignment

from .power import _red_mask


def _polar_plate_centre(red, expected_x, expected_y):
    """Locate a straight plate followed by the narrowing ink of a curved plate."""
    height, width = red.shape
    candidates = []
    for y in range(max(0, round(expected_y) - 15), min(height - 12, round(expected_y) + 10)):
        left, right = max(0, round(expected_x) - 21), min(width, round(expected_x) + 22)
        row = red[y, left:right]
        indices = np.flatnonzero(row)
        if not len(indices):
            continue
        groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        longest = max(groups, key=len)
        if len(longest) < 24:
            continue
        cx = left + (longest[0] + longest[-1]) / 2
        if abs(cx - expected_x) > 9:
            continue
        arc = [int(red[yy, max(0, round(cx) - 17):min(width, round(cx) + 18)].sum())
               for yy in range(y + 7, y + 12)]
        if not any(9 <= count <= 22 for count in arc) or max(arc) >= 25:
            continue
        centre = (cx, y + 6)
        if math.dist(centre, (expected_x, expected_y)) <= 15:
            candidates.append(centre)
    if not candidates:
        return None
    groups = []
    for point in candidates:
        if not groups or point[1] > groups[-1][-1][1] + 1:
            groups.append([point])
        else:
            groups[-1].append(point)
    groups = [group for group in groups if len(group) >= 2]
    if len(groups) != 1:
        return None
    return (float(statistics.median(point[0] for point in groups[0])),
            float(statistics.median(point[1] for point in groups[0])))


def _polar_lead(red, cx, cy):
    height, width = red.shape
    top, bottom = max(0, round(cy) - 55), min(height, round(cy) + 56)
    columns = []
    for x in range(max(0, round(cx) - 4), min(width, round(cx) + 5)):
        ys = np.flatnonzero(red[top:bottom, x]) + top
        if len(ys) >= 60 and 60 <= ys[-1] - ys[0] <= 105:
            columns.append((len(ys), x, int(ys[0]), int(ys[-1])))
    if not columns:
        return None
    _, x, first, last = max(columns)
    return x, first, last


def correct_polar_capacitor_geometry(detections, rgb):
    """Correct misbound polar capacitors using same-sheet anchors and red plates."""
    from .segment import NOMINAL_FOOTPRINT

    red = _red_mask(rgb)
    trusted = []
    for item in detections:
        if item.get("type") != "c" or item.get("orientation") != "v" or not item.get("text_anchor"):
            continue
        centre = _polar_plate_centre(red, *item["centre"])
        if centre is not None and math.dist(centre, item["centre"]) <= 10:
            trusted.append(item)
    if len(trusted) < 2:
        return
    trusted_ids = {id(item) for item in trusted}
    leads = [(item, _polar_lead(red, *item["centre"])) for item in trusted]
    leads = [(item, lead) for item, lead in leads if lead is not None]
    if len(leads) < 2:
        return
    upper = statistics.median(item["centre"][1] - lead[1] for item, lead in leads)
    lower = statistics.median(lead[2] - item["centre"][1] for item, lead in leads)
    if not (30 <= upper <= 55 and 30 <= lower <= 55):
        return
    offsets = []
    for item in trusted:
        box = item["text_anchor"]["bbox"]
        offsets.append((item["centre"][0] - (box[0] + box[2]) / 2,
                        item["centre"][1] - (box[1] + box[3]) / 2))
    dx = statistics.median(value[0] for value in offsets)
    dy = statistics.median(value[1] for value in offsets)
    if max(abs(value[0] - dx) for value in offsets) > 18:
        return
    box_sizes = [(item["output_bbox"][2] - item["output_bbox"][0],
                  item["output_bbox"][3] - item["output_bbox"][1])
                 for item in trusted if item.get("output_bbox")]
    corrected = []
    for item in detections:
        if item.get("type") != "c" or id(item) in trusted_ids or not item.get("text_anchor"):
            continue
        box = item["text_anchor"]["bbox"]
        expected = ((box[0] + box[2]) / 2 + dx, (box[1] + box[3]) / 2 + dy)
        centre = _polar_plate_centre(red, *expected)
        if centre is None or math.dist(centre, expected) > 12 or math.dist(centre, item["centre"]) <= 18:
            continue
        item["centre"] = [float(v) for v in centre]
        item["orientation"] = "v"
        body_w, body_h = NOMINAL_FOOTPRINT["c"]["v"]
        item["bbox"] = [centre[0] - body_w / 2, centre[1] - body_h / 2,
                        centre[0] + body_w / 2, centre[1] + body_h / 2]
        if box_sizes and item.get("output_bbox"):
            out_w = statistics.median(size[0] for size in box_sizes)
            out_h = statistics.median(size[1] for size in box_sizes)
            item["output_bbox"] = [centre[0] - out_w / 2, centre[1] - out_h / 2,
                                   centre[0] + out_w / 2, centre[1] + out_h / 2]
        corrected.append(item)
    for item in trusted + corrected:
        lead = _polar_lead(red, *item["centre"])
        if lead is None:
            continue
        x, _, _ = lead
        cy = item["centre"][1]
        item["pins"] = [
            {"number": "1", "name": "1", "point": (float(x), float(cy - upper))},
            {"number": "2", "name": "2", "point": (float(x), float(cy + lower))},
        ]


def find_capacitor_plates(rgb, *, observed_plate_mask=None):
    from .segment import split_wires

    if observed_plate_mask is None:
        red = _red_mask(rgb).astype(np.uint8)
    else:
        mask=np.asarray(observed_plate_mask)
        if mask.shape!=rgb.shape[:2] or not np.isin(mask,(0,1)).all():
            raise ValueError('Observed plate mask must be same-size binary evidence')
        red=mask.astype(np.uint8)
    segments = split_wires(red, 20, 6)["segments"]
    axes = {"h": [], "v": []}
    for (x1, y1), (x2, y2) in segments:
        axis = "h" if abs(x2 - x1) > abs(y2 - y1) else "v"
        lo, hi = sorted((x1, x2) if axis == "h" else (y1, y2))
        if 20 <= hi - lo <= 85:
            cross = (y1 + y2) / 2 if axis == "h" else (x1 + x2) / 2
            axes[axis].append((lo, hi, cross))
    candidates = []
    for axis, lines in axes.items():
        for index, first in enumerate(lines):
            for second in lines[index + 1:]:
                separation = abs(first[2] - second[2])
                overlap = min(first[1], second[1]) - max(first[0], second[0])
                short = min(first[1] - first[0], second[1] - second[0])
                if not (6 <= separation <= 22 and overlap >= 0.75 * short):
                    continue
                if max(first[1] - first[0], second[1] - second[0]) > 1.25 * short:
                    continue
                along = (max(first[0], second[0]) + min(first[1], second[1])) / 2
                across = (first[2] + second[2]) / 2
                centre = [along, across] if axis == "h" else [across, along]
                body = ([max(first[0], second[0]), min(first[2], second[2]),
                         min(first[1], second[1]), max(first[2], second[2])]
                        if axis == "h" else
                        [min(first[2], second[2]), max(first[0], second[0]),
                         max(first[2], second[2]), min(first[1], second[1])])
                if any(math.dist(centre, existing["centre"]) < 6 for existing in candidates):
                    continue
                candidates.append({"centre": centre, "bbox": body,
                                   "orientation": "v" if axis == "h" else "h"})
    return candidates


def assign_capacitor_plates(detections, plates, max_gap=80):
    from .segment import _gap

    capacitors = [item for item in detections if item.get("type") == "c" and
                  item.get("text_anchor") is not None]
    if not capacitors or not plates:
        return []
    costs = np.full((len(capacitors), len(plates)), 1e6)
    for row, item in enumerate(capacitors):
        for col, plate in enumerate(plates):
            gap = _gap(plate["bbox"], item["text_anchor"]["bbox"])
            distance = math.dist(plate["centre"], item["centre"])
            if gap <= max_gap and distance <= 100:
                costs[row, col] = gap + 0.1 * distance
    rows, cols = linear_sum_assignment(costs)
    return [(capacitors[row], plates[col]) for row, col in zip(rows, cols)
            if costs[row, col] < 1e6]


def recover_missing_capacitors(detections, texts, rgb, sheet_scale=1.0, max_components=8):
    """Recover only unambiguous labelled plate pairs with two visible red leads."""
    from .segment import NOMINAL_FOOTPRINT, SCALED_FOOTPRINT, _gap, classify_designator
    from .visible_ic_pins import _horizontal_leads
    from .small_reference_words import confirmed_reference_score

    red = _red_mask(rgb)
    plates = find_capacitor_plates(rgb)
    assigned = {tuple(plate["bbox"]) for _, plate in assign_capacitor_plates(detections, plates)}
    known = {item["designator"] for item in detections}
    supported = []
    for plate in plates:
        if tuple(plate["bbox"]) in assigned:
            continue
        a, b, c, d = plate["bbox"]
        vertical = plate["orientation"] == "v"
        box = [b, a, d, c] if vertical else [a, b, c, d]
        mask = red.T if vertical else red
        first, second = (_horizontal_leads(mask, box, side) for side in ("left", "right"))
        if len(first) != 1 or len(second) != 1 or abs(first[0][1] - second[0][1]) > 2:
            continue
        terminals = [[y, x] if vertical else [x, y] for x, y in (first[0], second[0])]
        supported.append((plate, terminals))
    proposals = []
    for text in texts:
        key = text["text"].strip()
        observed_score = max(text.get('score',0),confirmed_reference_score(text) or 0)
        if key in known or classify_designator(key) != "c" or observed_score < .95:
            continue
        a, b, c, d = text["bbox"]
        patch = red[max(0, int(b)):min(rgb.shape[0], math.ceil(d)),
                    max(0, int(a)):min(rgb.shape[1], math.ceil(c))]
        if patch.size and patch.mean() > .08:
            continue
        centre = ((a + c) / 2, (b + d) / 2)
        choices = [(plate, terminals) for plate, terminals in supported
                   if _gap(plate["bbox"], text["bbox"]) <= max(12, min(24, (d - b) * 1.2))
                   and math.dist(centre, plate["centre"]) <= 50
                   and not (plate["bbox"][0] <= centre[0] <= plate["bbox"][2] and
                            plate["bbox"][1] <= centre[1] <= plate["bbox"][3])]
        if len(choices) == 1:
            proposals.append((text, *choices[0]))
    added = 0
    for text, plate, terminals in proposals:
        key = text["text"].strip()
        if (added >= max_components or key in known or
                sum(p[0]["text"].strip() == key for p in proposals) != 1 or
                sum(p[1]["bbox"] == plate["bbox"] for p in proposals) != 1):
            continue
        cx, cy = plate["centre"]
        orientation = plate["orientation"]
        width, height = NOMINAL_FOOTPRINT["c"][orientation]
        out_w, out_h = [value * sheet_scale for value in SCALED_FOOTPRINT["c"][orientation]]
        # Preserve the existing canonical passive numbering, not source-CAD pin order.
        ordered = list(reversed(terminals)) if orientation == "v" else terminals
        pins = [{"number": str(index), "name": str(index), "point": point}
                for index, point in enumerate(ordered, 1)]
        detections.append({"designator": key, "type": "c", "name": None, "value": None,
                           "centre": [cx, cy], "orientation": orientation,
                           "bbox": [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
                           "output_bbox": [cx - out_w / 2, cy - out_h / 2, cx + out_w / 2, cy + out_h / 2],
                           "text_anchor": text, "score": float(text["score"]), "pins": pins,
                           "visible_passive_pins": True})
        known.add(key)
        added += 1
    return added
