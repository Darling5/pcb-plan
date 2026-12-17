"""Detect power symbols by their visible labels and nearby symbol ink.

The generated component ID is stable but deliberately unrelated to the random
source ID in the GT.  This module never reads GT or competition metadata.
"""
from __future__ import annotations

import re
import math

import cv2
import numpy as np

from .io_utils import require


_VOLTAGE_MAGNITUDE = r"(?:\d+(?:[.,]\d+)?V|\d+V\d+)"
VOLTAGE_LABEL = re.compile(rf"(?:[+-]?{_VOLTAGE_MAGNITUDE}|VCC|VIN|VOUT|VDD(?:_{_VOLTAGE_MAGNITUDE})?)",
                           re.IGNORECASE)
FOOTPRINT = {"gnd": (20.0, 19.0), "v": (10.0, 10.0)}


def classify_power_label(value):
    label = str(value).strip()
    if label.upper() == "GND":
        return "gnd"
    if VOLTAGE_LABEL.fullmatch(label):
        return "v"
    return None



def is_power_network_label(value):
    """Guard rail scope without claiming that a visible power symbol exists.

    Battery rail names can appear in ordinary network-port outlines.  They
    still have local power scope, while model names and sense/control signals
    must not acquire that role by prefix matching.
    """
    label = str(value).strip().upper()
    battery_rails = {"BAT", "BATT", "VBAT", "VBATT", "V_BAT", "V_BATT"}
    return (classify_power_label(label) is not None or
            label.rstrip("+-") in battery_rails and
            len(label)-len(label.rstrip("+-")) <= 1)


def normalize_power_label(value):
    label = str(value).strip()
    if label.upper() in {"VIN", "VOUT", "VCC"}:
        return label.upper()
    if classify_power_label(label) == "v" and label.endswith("v"):
        return label[:-1] + "V"
    return label


def _red_mask(rgb):
    pixels = np.asarray(rgb).astype(np.int16)
    return ((pixels[:, :, 0] > pixels[:, :, 1] + 25)
            & (pixels[:, :, 0] > pixels[:, :, 2] + 20)
            & (pixels[:, :, 0] > 90))


def _has_nearby_red(red, bbox, radius=26):
    x1, y1, x2, y2 = bbox
    height, width = red.shape
    left = max(0, int(x1) - radius)
    top = max(0, int(y1) - radius)
    right = min(width, int(x2) + radius + 1)
    bottom = min(height, int(y2) + radius + 1)
    return int(red[top:bottom, left:right].sum()) >= 8


def _inside_box(x, y, bbox, margin=2):
    return (bbox[0] - margin <= x <= bbox[2] + margin
            and bbox[1] - margin <= y <= bbox[3] + margin)


def voltage_body_candidates(rgb, *, allow_bar_join_flare=False, observed_body_mask=None):
    """Isolated raw-red T bodies, not power identity or contact predictions."""
    if not isinstance(allow_bar_join_flare, bool):
        raise ValueError('Voltage bar join flare mode must be boolean')
    if observed_body_mask is None:
        red = _red_mask(rgb).astype(np.uint8)
    else:
        supplied=np.asarray(observed_body_mask)
        require(supplied.shape==rgb.shape[:2] and np.isin(supplied,(0,1)).all(),
                'Observed voltage-body mask must be same-size binary ink')
        red=supplied.astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    bodies = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not (8 <= width <= 100 and 8 <= height <= 100 and .5 <= width / height <= 2):
            continue
        if x == 0 or y == 0 or x + width == red.shape[1] or y + height == red.shape[0]:
            continue
        body = labels[y:y + height, x:x + width] == index
        rotations = []
        for rotation in range(4):
            view = np.rot90(body, rotation)
            h, w = view.shape
            bars = np.flatnonzero(view.sum(axis=1) >= .7 * w)
            if not len(bars) or bars[0] > 1 or bars[-1] >= max(2, math.ceil(.25 * h)):
                continue
            if len(bars) != bars[-1] - bars[0] + 1:
                continue
            tail = view[bars[-1] + 1:]
            if allow_bar_join_flare and len(tail) > 1:
                shoulder = np.flatnonzero(tail[0])
                groups = np.split(shoulder, np.flatnonzero(np.diff(shoulder) > 1)+1)
                stem_columns = np.nonzero(tail[1:])[1]
                stem_centre = float(np.median(stem_columns)) if len(stem_columns) else -1
                core = [group for group in groups if len(group) and group[0] <= stem_centre <= group[-1]]
                fringe = [group for group in groups if len(group) and not group[0] <= stem_centre <= group[-1]]
                if (max(3, .25*w) < len(shoulder) <= .6*w and
                        len(core) == 1 and abs(float(core[0].mean())-stem_centre) <= 2 and
                        sum(len(group) for group in fringe) <= 2):
                    tail = tail[1:]
            counts = tail.sum(axis=1)
            if len(tail) < .5 * h or (counts == 0).any() or (counts > max(3, .25 * w)).any():
                continue
            xs = np.nonzero(tail)[1]
            if xs.min() < .25 * w or xs.max() > .75 * w:
                continue
            rotations.append(rotation)
        if len(rotations) == 1:
            bodies.append({"bbox": [int(x), int(y), int(x + width), int(y + height)],
                           "rotation": rotations[0], "red_pixels": int(area)})
    return bodies


def fit_voltage_symbol_body(rgb, expected_bbox, *, blocked_boxes=(), candidates=None):
    """Fit an existing voltage estimate to one observable, unowned T body."""
    from .symbol_ownership import enclosure_evidence
    bodies = voltage_body_candidates(rgb) if candidates is None else candidates
    cx = (expected_bbox[0] + expected_bbox[2]) / 2
    cy = (expected_bbox[1] + expected_bbox[3]) / 2
    choices = []
    for body in bodies:
        box = body["bbox"]
        if not _inside_box(cx, cy, box, margin=3):
            continue
        if any(min(box[2], b[2]) > max(box[0], b[0]) and
               min(box[3], b[3]) > max(box[1], b[1]) for b in blocked_boxes):
            continue
        if enclosure_evidence(rgb, box):
            continue
        paired = False
        for other in bodies:
            if (other["rotation"] - body["rotation"]) % 4 != 2:
                continue
            b = other["bbox"]
            gap = math.hypot(max(0, box[0] - b[2], b[0] - box[2]),
                             max(0, box[1] - b[3], b[1] - box[3]))
            if gap <= max(3, .5 * min(box[2] - box[0], box[3] - box[1])):
                paired = True
                break
        if not paired:
            choices.append(body)
    return dict(choices[0]) if len(choices) == 1 else None


def raw_voltage_body_contact(rgb, body, *, measured_green_contact=False):
    """Measure a red stem end and continuous green ink, without a wire model."""
    if type(measured_green_contact) is not bool:
        raise ValueError('Measured green voltage contact mode must be boolean')
    left, top, right, bottom = body["bbox"]
    red = _red_mask(rgb[top:bottom, left:right])
    if int(red.sum()) != body["red_pixels"]:
        return None
    rotation = body["rotation"]
    view = np.rot90(red, rotation)
    xs = np.flatnonzero(view[-1])
    if not len(xs):
        return None
    u, v = float(xs.mean()), view.shape[0] - 1
    width, height = right - left, bottom - top
    x, y = ((u, v) if rotation == 0 else (width - 1 - v, u) if rotation == 1 else
            (width - 1 - u, height - 1 - v) if rotation == 2 else (v, height - 1 - u))
    x, y = x + left, y + top
    dx, dy = ((0, 1), (-1, 0), (0, -1), (1, 0))[rotation]
    a, b = max(0, math.floor(x) - 7), max(0, math.floor(y) - 7)
    c, d = min(rgb.shape[1], math.ceil(x) + 8), min(rgb.shape[0], math.ceil(y) + 8)
    pixels = rgb[b:d, a:c].astype(np.int16)
    yy, xx = np.mgrid[b:d, a:c]
    along = (xx - x) * dx + (yy - y) * dy
    across = np.abs((xx - x) * dy - (yy - y) * dx)
    corridor = (along >= -1) & (along <= 6) & (across <= 2)
    ink = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25) &
           (pixels.max(axis=2) - pixels.min(axis=2) > 25) & corridor)
    _, labels = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    seeds = set(np.unique(labels[(along >= -1) & (along <= .5) & (across <= 1)])) - {0}
    if len(seeds) != 1:
        return None
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25) & (labels == next(iter(seeds))) &
             (along >= .5) & (across <= 1))
    if measured_green_contact:
        # Measure the first of three consecutive strong-green slices belonging
        # to the same original ink component as this complete red body. The
        # intervening pixels must actually exist; a blank gap cannot qualify.
        for step in range(1,5):
            rows=[green & (np.abs(along-(step+k))<.5) for k in range(3)]
            if all(row.any() for row in rows):
                point=[float(xx[rows[0]].mean()),float(yy[rows[0]].mean())]
                return {"point":point,"direction":[dx,dy],"green_pixels":int(green.sum()),
                        "red_stem_endpoint":[float(x),float(y)],
                        "evidence":"first_three_consecutive_connected_green_slices"}
        return None
    if int(green.sum()) < 3 or not (green & (along <= 3)).any():
        return None
    return {"point": [x, y], "direction": [dx, dy], "green_pixels": int(green.sum())}


def voltage_body_contact(rgb, body, segments, *, measured_green_contact=False):
    """Require raw red/green contact and a nearby aligned extracted wire."""
    from .topology import project
    contact = raw_voltage_body_contact(rgb, body,measured_green_contact=measured_green_contact)
    if contact is None:
        return None
    dx, dy = contact['direction']
    near = [s for s in segments if project(contact['point'], s)[0] <= 2 and
            (abs(s[1][0]-s[0][0]) <= 2 if dy else abs(s[1][1]-s[0][1]) <= 2)]
    return contact if near else None


def _voltage_projection_plan(red, body, contact, wires, other_points):
    from .topology import project, segment_hits
    point = contact["point"]
    dx, dy = contact["direction"]
    updates = []
    for index, segment in enumerate(wires):
        if project(point, segment)[0] > 2:
            continue
        if (abs(segment[1][0] - segment[0][0]) if dy else
                abs(segment[1][1] - segment[0][1])) > 2:
            continue
        for end_index, end in enumerate(segment):
            other = segment[1 - end_index]
            along = lambda p: (p[0] - point[0]) * dx + (p[1] - point[1]) * dy
            if not (_inside_box(*end, body["bbox"], margin=1) and
                    along(end) < -.5 and along(other) > 1):
                continue
            if any(math.dist(end, p) <= 2 for p in other_points):
                return None, "endpoint_owned_by_other_pin"
            removed = [end, point]
            for j, wire in enumerate(wires):
                if j != index and any(math.dist(hit, point) > 1e-7
                                      for hit in segment_hits(removed, wire)):
                    return None, "shared_or_crossed_symbol_lead"
            samples = max(2, math.ceil(math.dist(end, point)) + 1)
            for x, y in zip(np.linspace(end[0], point[0], samples),
                            np.linspace(end[1], point[1], samples)):
                xx, yy = round(x), round(y)
                if not (0 <= yy < red.shape[0] and 0 <= xx < red.shape[1] and red[yy, xx]):
                    return None, "removed_lead_not_raw_red"
            updates.append({"wire": index, "end": end_index, "before": list(end), "after": list(point)})
    return updates, None


def _commit_voltage_contacts(rgb, pins, wires, jobs):
    # Plan against one frozen projection so one component cannot change another's evidence.
    snapshot = [[list(p) for p in segment] for segment in wires]
    red = _red_mask(rgb)
    planned, owners = [], {}
    for item, body, contact in jobs:
        cid = item["designator"]
        others = [[pin["point"]["x"], pin["point"]["y"]]
                  for key, group in pins.items() if key != cid for pin in group.values()]
        updates, reason = _voltage_projection_plan(red, body, contact, snapshot, others)
        if reason:
            item["voltage_body_evidence"]["contact_rejected"] = reason
            continue
        planned.append((item, contact, updates))
        for update in updates:
            owners.setdefault((update["wire"], update["end"]), []).append(cid)
    for item, contact, updates in planned:
        if any(len(owners[(u["wire"], u["end"])]) != 1 for u in updates):
            item["voltage_body_evidence"]["contact_rejected"] = "ambiguous_projection_owner"
            continue
        cid = item["designator"]
        previous = dict(pins[cid]["pin_1"]["point"])
        for update in updates:
            wires[update["wire"]][update["end"]] = list(update["after"])
        x, y = contact["point"]
        pins[cid]["pin_1"]["point"] = {"x": x, "y": y}
        item["voltage_body_evidence"]["contact"] = {**contact, "previous_point": previous,
                                                   "wire_projection": updates}


def _source_voltage_literal(rgb, text, type_code):
    """Preserve punctuation from the already-owned OCR word's source pixels.

    The glyph observer requires agreement at three raster thresholds and
    abstains on ambiguous glyph inventories. Never search from a later symbol
    bbox or replace other same-page labels by numeric equivalence.
    """
    literal = normalize_power_label(text["text"])
    if type_code == "v":
        from .power_punctuation_geometry import voltage_punctuation_evidence
        evidence = voltage_punctuation_evidence(rgb, text)
        if evidence is not None:
            literal = normalize_power_label(evidence["observed_literal"])
    return literal


def detect_power_symbols(rgb, texts, existing, *, exclusive_texts=False, text_review=None):
    """Return candidate v/gnd components from OCR labels outside known symbols.

    Red drawings must have nearby red ink.  Grayscale drawings use the OCR label
    alone because hue cannot disambiguate their symbol.  Pin recovery is handled
    separately; candidate components carry no invented pin numbers or points.
    """
    red = _red_mask(rgb)
    colored = int(red.sum()) >= 100
    boxes = [item["bbox"] for item in existing]
    candidates = []
    for text in texts:
        type_code = classify_power_label(text.get("text", ""))
        if type_code is None:
            continue
        box = text["bbox"]
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        if any(_inside_box(cx, cy, item) for item in boxes):
            continue
        if colored and not _has_nearby_red(red, box):
            continue
        width, height = FOOTPRINT[type_code]
        candidates.append({
            "type": type_code,
            "bbox": [cx - width / 2, cy - height / 2,
                     cx + width / 2, cy + height / 2],
            "centre": [cx, cy],
            "orientation": "power",
            "text_anchor": text,
            "name": None,
            "value": _source_voltage_literal(rgb, text, type_code),
            "pins": [],
            "score": float(text.get("score", 0.0)),
        })
    candidates.sort(key=lambda item: (item["centre"][1], item["centre"][0]))
    for index, candidate in enumerate(candidates, 1):
        candidate["designator"] = f"∅{10000 + index}"
    if exclusive_texts:
        from .power_label_review import suppress_weak_duplicate_candidates
        candidates, review = suppress_weak_duplicate_candidates(candidates)
        if text_review is not None:
            text_review.update(review)
    return candidates


def attach_power_pins(detections, pins, segments, max_gap=8.0, components=None, *,
                      rgb=None, fit_voltage_bodies=False, refine_voltage_contacts=False,
                      emitted_segments=None):
    """Place a power pin on the visible lead nearest its expected symbol tip.

    OCR locates the symbol body, not its electrical tip. A pin is emitted only
    when an aligned wire supports one unambiguous outward direction.
    """
    bodies = []
    blocked = {}
    jobs = []
    require(not refine_voltage_contacts or (fit_voltage_bodies and emitted_segments is not None),
            "Voltage contacts require body geometry and an explicit emitted-wire projection")
    if fit_voltage_bodies:
        require(rgb is not None, "Voltage body fitting requires the original image")
        bodies = voltage_body_candidates(rgb)
        entries = components.items() if components is not None else (
            (item["designator"], item) for item in detections)
        blocked = {cid: list(c["bbox"]) for cid, c in entries if c.get("bbox") is not None}
    for item in detections:
        if item.get("type") not in ("gnd", "v") or item.get("pins"):
            continue
        if item.get("type") == "gnd" and item.get("power_tip") is not None:
            x, y = item["power_tip"]
            pins[item["designator"]] = {
                "pin_1": {"pinname": "Pin1", "point": {"x": float(x), "y": float(y)}}
            }
            continue
        cx, cy = item["centre"]
        radius = 48.0 if item["type"] == "gnd" else 27.0
        candidates = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            target = (cx + radius * dx, cy + radius * dy)
            for start, end in segments:
                sx, sy = start
                ex, ey = end
                vx, vy = ex - sx, ey - sy
                length2 = vx * vx + vy * vy
                if length2 < 1:
                    continue
                if dx and abs(vx) < 3 * abs(vy):
                    continue
                if dy and abs(vy) < 3 * abs(vx):
                    continue
                t = min(1.0, max(0.0, ((target[0] - sx) * vx + (target[1] - sy) * vy) / length2))
                point = (sx + t * vx, sy + t * vy)
                gap = math.dist(point, target)
                if gap <= max_gap:
                    candidates.append((gap, dx, dy, point))
        candidates.sort(key=lambda entry: entry[0])
        if not candidates:
            continue
        best = candidates[0]
        if any((dx, dy) != (best[1], best[2]) and gap - best[0] < 3
               for gap, dx, dy, _ in candidates[1:]):
            continue
        cid = item["designator"]
        pins[cid] = {"pin_1": {"pinname": "Pin1",
                                "point": {"x": float(best[3][0]), "y": float(best[3][1])}}}
        dx, dy = best[1], best[2]
        offset = 20.0 if item["type"] == "gnd" else 12.0
        width, height = ((42.0, 20.0) if item["type"] == "gnd" else (22.0, 12.0))
        if dx:
            width, height = height, width
        body_x, body_y = cx + dx * offset, cy + dy * offset
        bbox = [body_x - width / 2, body_y - height / 2,
                body_x + width / 2, body_y + height / 2]
        if fit_voltage_bodies and item["type"] == "v":
            body = fit_voltage_symbol_body(rgb, bbox,
                                           blocked_boxes=[b for key, b in blocked.items() if key != cid],
                                           candidates=bodies)
            if body is not None:
                item["voltage_body_evidence"] = {"expected_bbox": list(bbox), **body}
                bbox = list(body["bbox"])
                if refine_voltage_contacts:
                    contact = voltage_body_contact(rgb, body, segments)
                    if contact is not None and contact["direction"] == [dx, dy]:
                        jobs.append((item, body, contact))
        item["bbox"] = bbox
        if components is not None and cid in components:
            components[cid]["bbox"] = bbox
    if refine_voltage_contacts:
        _commit_voltage_contacts(rgb, pins, emitted_segments, jobs)
