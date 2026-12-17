"""Recognize boxed multi-pole switches from paired red body compartments."""
from __future__ import annotations

import re

import cv2
import numpy as np

from .power import _red_mask
from .wire import _runs


SWITCH_LABEL = re.compile(r"SW[0-9]+[A-Za-z]?", re.IGNORECASE)


def _gap(a, b):
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return (dx * dx + dy * dy) ** 0.5


def _iou(a, b):
    area = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return area / max(1.0, total - area)


def _runs_of_true(values):
    indices = np.flatnonzero(values)
    groups = []
    for index in indices:
        if groups and index <= groups[-1][-1] + 1:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return groups


def _boxed_switch_pins(red, body, texts):
    """Recover a visibly numbered 16-pin perimeter, if every lead is present."""
    x1, y1, x2, y2 = (round(value) for value in body)
    height, width = red.shape
    if x1 < 42 or y1 < 34 or x2 + 42 >= width or y2 + 34 >= height:
        return []
    def row_xs(start, stop):
        counts = red[start:stop, x1 - 25:x2 + 25].sum(axis=0)
        groups = _runs_of_true(counts >= 8)
        return [x1 - 25 + min(group,
                              key=lambda index: (-counts[index],
                                                 abs(index - (group[0] + group[-1]) / 2)))
                for group in groups if len(group) <= 12]

    top = row_xs(y1 - 30, y1 - 3)
    bottom = row_xs(y2 + 3, y2 + 30)
    if len(top) != 6 or len(bottom) != 6 or any(abs(a - b) > 3 for a, b in zip(top, bottom)):
        return []
    xs = [round((a + b) / 2) for a, b in zip(top, bottom)]
    if any(b - a < 12 for a, b in zip(xs, xs[1:])):
        return []

    def side_ys(start, stop):
        counts = red[y1 - 4:y2 + 5, start:stop].sum(axis=1)
        groups = _runs_of_true(counts >= 12)
        return [y1 - 4 + round((group[0] + group[-1]) / 2)
                for group in groups if len(group) <= 9]

    left = side_ys(x1 - 41, x1 - 12)
    right = side_ys(x2 + 12, x2 + 42)
    if len(left) != 2 or len(right) != 2 or any(abs(a - b) > 3 for a, b in zip(left, right)):
        return []
    ys = [round((a + b) / 2) for a, b in zip(left, right)]
    if ys[1] - ys[0] < 20:
        return []
    for number, y in (("16", ys[0]), ("15", ys[1])):
        if not any(str(text.get("text", "")).strip() == number and
                   x2 <= text["bbox"][0] <= x2 + 45 and
                   abs((text["bbox"][1] + text["bbox"][3]) / 2 - y) <= 25
                   for text in texts):
            return []

    top_ink = [np.flatnonzero(red[y1 - 30:y1 - 3, x - 1:x + 2].any(axis=1)) for x in xs]
    bottom_ink = [np.flatnonzero(red[y2 + 3:y2 + 30, x - 1:x + 2].any(axis=1)) for x in xs]
    if any(not len(ink) for ink in top_ink + bottom_ink):
        return []
    top_tips = [int(ink[0]) + y1 - 30 for ink in top_ink]
    bottom_tips = [int(ink[-1]) + y2 + 3 for ink in bottom_ink]
    top_y = round(float(np.median(top_tips)))
    bottom_y = round(float(np.median(bottom_tips)))
    left_ink = [x for x in range(x1 - 41, x1 - 12)
                if red[ys[0] - 1:ys[0] + 2, x].any()]
    right_ink = [x for x in range(x2 + 12, x2 + 42)
                 if red[ys[0] - 1:ys[0] + 2, x].any()]
    if not left_ink or not right_ink:
        return []
    left_x, right_x = min(left_ink), max(right_ink)
    positions = ([(x, bottom_y) for x in xs] +
                 [(x, top_y) for x in reversed(xs)] +
                 [(left_x, ys[0]), (left_x, ys[1]),
                  (right_x, ys[1]), (right_x, ys[0])])
    return [{"number": number, "name": str(number),
             "point": [float(x), float(y)]}
            for number, (x, y) in enumerate(positions, 1)]


def find_boxed_switches(rgb, texts):
    labels = [text for text in texts if SWITCH_LABEL.fullmatch(str(text.get("text", "")).strip())]
    if not labels:
        return []
    mask = (_red_mask(rgb).astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (60 <= width <= 400 and 20 <= height <= 150):
            continue
        box = [float(x), float(y), float(x + width), float(y + height)]
        if any(_iou(box, old) > 0.75 for old in boxes):
            continue
        boxes.append(box)

    bodies = []
    for i, first in enumerate(boxes):
        for second in boxes[i + 1:]:
            upper, lower = (first, second) if first[1] <= second[1] else (second, first)
            if not (0 <= lower[1] - upper[3] <= 30):
                continue
            if abs(lower[0] - upper[0]) > 8 or abs(lower[2] - upper[2]) > 8:
                continue
            body = [min(upper[0], lower[0]), upper[1],
                    max(upper[2], lower[2]), lower[3]]
            if 80 <= body[2] - body[0] <= 400 and 65 <= body[3] - body[1] <= 300:
                bodies.append(body)

    output = []
    used = set()
    for label in labels:
        choices = [(max(_gap(body, label["bbox"]), 0.0), index, body)
                   for index, body in enumerate(bodies) if index not in used and
                   _gap(body, label["bbox"]) <= 80 and
                   label["bbox"][3] <= body[1] + 10]
        if not choices:
            continue
        _, index, body = min(choices)
        used.add(index)
        cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
        name = label["text"].strip().upper()
        pins = _boxed_switch_pins(mask > 0, body, texts)
        output.append({"designator": name, "type": "switch", "bbox": body,
                       "centre": [cx, cy], "orientation": "box", "pins": pins,
                       "name": name, "value": None, "text_anchor": label,
                       "score": float(label["score"])})
    return output


def find_rail_switches(rgb, texts, occupied=()):
    """Recognize small switches drawn between two parallel red rails."""
    labels = [text for text in texts if SWITCH_LABEL.fullmatch(str(text.get("text", "")).strip())
              and text["text"].strip().upper() not in occupied]
    if not labels:
        return []
    red = _red_mask(rgb).astype(np.uint8)
    rails = [run for run in _runs(red, False, 70, 8)
             if 70 <= run["b"] - run["a"] <= 250]
    bodies = []
    for i, first in enumerate(rails):
        for second in rails[i + 1:]:
            left, right = ((first, second) if first["fixed"] <= second["fixed"]
                           else (second, first))
            separation = right["fixed"] - left["fixed"]
            overlap = min(left["b"], right["b"]) - max(left["a"], right["a"])
            if 25 <= separation <= 80 and overlap >= 60:
                bodies.append([float(left["fixed"]), float(max(left["a"], right["a"])),
                               float(right["fixed"] + 1), float(min(left["b"], right["b"]) + 1)])

    output = []
    used = set()
    for label in labels:
        choices = [(abs(body[2] - label["bbox"][0]) +
                    abs((body[1] + body[3]) / 2 -
                        (label["bbox"][1] + label["bbox"][3]) / 2), index, body)
                   for index, body in enumerate(bodies) if index not in used and
                   0 <= label["bbox"][0] - body[2] <= 45 and
                   body[1] - 15 <= (label["bbox"][1] + label["bbox"][3]) / 2 <= body[3] + 15]
        if not choices:
            continue
        _, index, body = min(choices)
        used.add(index)
        cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
        name = label["text"].strip().upper()
        x_left, x_right = round(body[0]), round(body[2] - 1)
        y1, y2 = max(0, round(body[1] - 20)), min(red.shape[0], round(body[3] + 20))
        extents = []
        for x in (x_left, x_right):
            column = red[y1:y2, max(0, x - 1):min(red.shape[1], x + 2)].any(axis=1)
            ys = np.flatnonzero(column)
            if len(ys):
                extents.append((int(ys[0] + y1), int(ys[-1] + y1)))
        if not extents:
            continue
        top, bottom = min(extents, key=lambda span: span[1] - span[0])
        pins = [{"number": number, "name": pin_name, "point": [float(x), float(y)]}
                for number, pin_name, x, y in ((1, "A", x_left, bottom),
                                               (2, "B", x_left, top),
                                               (3, "C", x_right, bottom),
                                               (4, "D", x_right, top))]
        output.append({"designator": name, "type": "switch", "bbox": body,
                       "centre": [cx, cy], "orientation": "box", "pins": pins,
                       "name": name, "value": None, "text_anchor": label,
                       "score": float(label["score"])})
    return output
