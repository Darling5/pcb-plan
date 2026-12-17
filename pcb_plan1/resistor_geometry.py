"""Find drawn resistor bodies without using annotations or part-number lookups."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .power import _red_mask


def find_resistor_bodies(rgb):
    red = (_red_mask(rgb).astype(np.uint8) * 255)
    contours, _ = cv2.findContours(red, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    bodies = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        small, large = sorted((width, height))
        if not (12 <= small <= 45 and 20 <= large <= 120 and
                1.5 <= large / small <= 5.0):
            continue
        if cv2.contourArea(contour) / (width * height) < 0.83:
            continue
        body = [float(x), float(y), float(x + width), float(y + height)]
        if any(_iou(body, previous) > 0.75 for previous in bodies):
            continue
        bodies.append(body)
    return bodies


def assign_resistor_bodies(detections, bodies, max_gap=80.0):
    resistors = [item for item in detections if item.get("type") == "r" and
                 item.get("text_anchor") is not None]
    if not resistors or not bodies:
        return []
    costs = np.full((len(resistors), len(bodies)), 1e6)
    for row, item in enumerate(resistors):
        for col, body in enumerate(bodies):
            gap = _gap(body, item["text_anchor"]["bbox"])
            if gap > max_gap:
                continue
            centre = ((body[0] + body[2]) / 2, (body[1] + body[3]) / 2)
            costs[row, col] = gap + 0.05 * math.dist(centre, item["centre"])
    rows, cols = linear_sum_assignment(costs)
    return [(resistors[row], bodies[col]) for row, col in zip(rows, cols)
            if costs[row, col] < 1e6]


def recover_missing_resistors(detections, texts, bodies):
    from .segment import (NOMINAL_FOOTPRINT, classify_designator,
                          synthesize_passive_pins)

    known = {item["designator"] for item in detections}
    assigned = {tuple(body) for _, body in assign_resistor_bodies(detections, bodies)}
    for text in texts:
        designator = text["text"].strip()
        if designator in known or classify_designator(designator) != "r":
            continue
        candidates = []
        for body in bodies:
            if tuple(body) in assigned:
                continue
            gap = _gap(body, text["bbox"])
            if gap > 12:
                continue
            cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
            tx = (text["bbox"][0] + text["bbox"][2]) / 2
            ty = (text["bbox"][1] + text["bbox"][3]) / 2
            if math.dist((cx, cy), (tx, ty)) > 50:
                continue
            candidates.append((gap + 0.1 * math.dist((cx, cy), (tx, ty)), body))
        if len(candidates) != 1:
            continue
        _, body = candidates[0]
        assigned.add(tuple(body))
        cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
        orientation = "h" if body[2] - body[0] > body[3] - body[1] else "v"
        width, height = NOMINAL_FOOTPRINT["r"][orientation]
        detections.append({
            "designator": designator, "type": "r", "bbox":
            [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
            "output_bbox": body, "centre": [cx, cy], "orientation": orientation,
            "text_anchor": text, "pins": synthesize_passive_pins(
                (cx, cy), orientation, "r", offset=max(body[2] - body[0], body[3] - body[1])),
            "score": float(text.get("score", 0.0)),
        })
        known.add(designator)


def _gap(a, b):
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def _iou(a, b):
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / max(1.0, area_a + area_b - overlap)
