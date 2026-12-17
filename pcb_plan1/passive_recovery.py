"""Recover anchored passives when wire subtraction fragments their red bodies."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .power import _red_mask


def _gap(a, b):
    return math.hypot(max(0, a[0] - b[2], b[0] - a[2]),
                      max(0, a[1] - b[3], b[1] - a[3]))


def _inductor_bodies(red):
    count, _, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    bodies = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if (55 <= width <= 105 and 7 <= height <= 25 and
                width >= 3.5 * height and area >= 150):
            bodies.append([x, y, x + width, y + height])
    return bodies


def _diode_bodies(red, label):
    height, width = red.shape
    a, b, c, d = label
    left, right = max(0, int(a) - 30), min(width, int(c) + 75)
    top, bottom = max(0, int(b) - 50), min(height, int(d) + 6)
    strokes = []
    for x in range(left, right):
        ys = np.flatnonzero(red[top:bottom, x]) + top
        if len(ys) >= 20 and 20 <= ys[-1] - ys[0] <= 40:
            strokes.append((x, int(ys[0]), int(ys[-1])))
    groups = []
    for stroke in strokes:
        if not groups or stroke[0] > groups[-1][-1][0] + 1:
            groups.append([stroke])
        else:
            groups[-1].append(stroke)
    bars = []
    for group in groups:
        if len(group) > 4:
            continue
        bars.append((int(np.median([v[0] for v in group])),
                     int(np.median([v[1] for v in group])),
                     int(np.median([v[2] for v in group]))))
    bodies = []
    for index, first in enumerate(bars):
        for second in bars[index + 1:]:
            separation = second[0] - first[0]
            if not (14 <= separation <= 36 and
                    abs(first[1] - second[1]) <= 5 and
                    abs(first[2] - second[2]) <= 5):
                continue
            upper, lower = min(first[1], second[1]), max(first[2], second[2])
            if int(red[upper:lower + 1, first[0] + 4:second[0] - 3].sum()) < 40:
                continue
            body = [first[0] - 1, upper, second[0] + 2, lower + 1]
            if _gap(body, label) <= 30:
                bodies.append(body)
    return bodies


def recover_missing_passives(detections, designators, rgb):
    from .segment import classify_designator, cathode_sign, synthesize_passive_pins

    red = _red_mask(rgb)
    known = {item["designator"] for item in detections}
    inductors = _inductor_bodies(red)
    recovered = []
    for text in designators:
        key = text["text"].strip()
        if key in known or text.get("score", 0) < 0.9:
            continue
        kind = classify_designator(key)
        if kind == "l":
            bodies = [box for box in inductors if _gap(box, text["bbox"]) <= 45]
        elif kind == "d":
            bodies = _diode_bodies(red, text["bbox"])
        else:
            continue
        if len(bodies) != 1:
            continue
        box = bodies[0]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if kind == "l":
            offset = (box[2] - box[0]) / 2 + 2
            polarity = None
        else:
            offset = (box[2] - box[0]) / 2 + 26
            polarity = cathode_sign(red.astype(np.uint8), (cx, cy), "h")
            if polarity == 0:
                continue
        recovered.append({
            "designator": key, "type": kind, "bbox": box,
            "output_bbox": box, "centre": [cx, cy], "orientation": "h",
            "text_anchor": text,
            "pins": synthesize_passive_pins((cx, cy), "h", kind,
                                              offset=offset, cathode_sign=polarity),
            "score": float(text["score"]), "name": None, "value": None,
        })
        known.add(key)
    detections.extend(recovered)


def refine_floating_inductor_contacts(perception, output, rgb, ink_threshold=60.0):
    """Reconnect isolated coil tips only along a visible short lead to a drawn rail."""
    from .segment import ink_mask

    singletons = {net["hyperGraph"][1:-1] for net in output["nets"].values()
                  if net["hyperGraph"].startswith("(") and
                  net["hyperGraph"].endswith(")") and "," not in net["hyperGraph"]}
    bodies = _inductor_bodies(_red_mask(rgb))
    if not bodies or not singletons:
        return False
    ink = ink_mask(rgb, ink_threshold)
    green = ((rgb[:, :, 1] > rgb[:, :, 0] * 1.4) &
             (rgb[:, :, 1] > rgb[:, :, 2] * 1.4))
    changed = False
    for designator, component in perception["components"].items():
        if component["type"] != "l":
            continue
        pins = perception["pins"].get(designator, {})
        if "pin_1" not in pins or "pin_2" not in pins:
            continue
        points = [pins[key]["point"] for key in ("pin_1", "pin_2")]
        cx = (points[0]["x"] + points[1]["x"]) / 2
        cy = (points[0]["y"] + points[1]["y"]) / 2
        nearby = [box for box in bodies if
                  abs((box[0] + box[2]) / 2 - cx) < 15 and
                  abs((box[1] + box[3]) / 2 - cy) < 15]
        if len(nearby) != 1:
            continue
        body = nearby[0]
        for number in ("1", "2"):
            if f"{designator}.{number}" not in singletons:
                continue
            point = pins["pin_" + number]["point"]
            x = float(body[0] - 1 if point["x"] < cx else body[2])
            y = float(body[3] - 2)
            point["x"], point["y"] = x, y
            changed = True
            rails = set()
            for start, end in perception["wires"]:
                if abs(start[1] - end[1]) > 1:
                    continue
                if min(start[0], end[0]) > x + 2 or max(start[0], end[0]) < x - 2:
                    continue
                rail_y = (start[1] + end[1]) / 2
                if not 15 < abs(rail_y - y) <= 30:
                    continue
                lo, hi = sorted((round(y), round(rail_y)))
                if (np.mean(ink[lo:hi + 1, round(x)]) >= 0.9 and
                        np.mean(green[lo:hi + 1, round(x)]) >= 0.4):
                    rails.add(float(rail_y))
            if len(rails) == 1:
                rail_y = rails.pop()
                perception["connectors"].append([[x, y], [x, rail_y]])
    return changed
