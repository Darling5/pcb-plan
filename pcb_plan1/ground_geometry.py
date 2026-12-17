"""Ground-symbol candidates from three progressively shorter red bars."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .power import _red_mask


def _has_bar_at(red, cx, cy, width):
    left = max(0, round(cx - width / 2))
    right = min(red.shape[1], round(cx + width / 2))
    if right - left < width * 0.9:
        return False
    rows = red[max(0, round(cy) - 2):min(red.shape[0], round(cy) + 3), left:right]
    return rows.size > 0 and max(int(row.sum() / 255) for row in rows) >= 0.75 * width


def _horizontal_ground_candidates(red):
    opened = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 8), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if 8 <= width <= 90 and 1 <= height <= 5:
            lines.append((x, y, width, height, x + width / 2, y + height / 2))

    candidates = {}
    for large in lines:
        if large[2] < 18:
            continue
        for middle in lines:
            if not 0.55 <= middle[2] / large[2] <= 0.85:
                continue
            if abs(middle[4] - large[4]) > 5:
                continue
            step = middle[5] - large[5]
            if not 3 <= abs(step) <= 15:
                continue
            for small in lines:
                if not 0.5 <= small[2] / middle[2] <= 0.85:
                    continue
                if abs(small[4] - large[4]) > 5:
                    continue
                if abs((small[5] - middle[5]) - step) > 2:
                    continue
                x1 = min(line[0] for line in (large, middle, small))
                y1 = min(line[1] for line in (large, middle, small))
                x2 = max(line[0] + line[2] for line in (large, middle, small))
                y2 = max(line[1] + line[3] for line in (large, middle, small))
                box = [float(x1), float(y1 - 10), float(x2), float(y2 + 10)]
                key = (round((x1 + x2) / 8), round((y1 + y2) / 8))
                direction = -1 if step > 0 else 1
                tip = [float(large[4]), float(large[5] + direction * 20)]
                candidates[key] = (box, tip)

    # A long ground bar can join adjacent red ink and disappear as a contour.
    # Two shorter centred bars plus the expected third stroke recover that case.
    for middle in lines:
        if not 20 <= middle[2] <= 40:
            continue
        for small in lines:
            if not 0.5 <= small[2] / middle[2] <= 0.75:
                continue
            if abs(small[4] - middle[4]) > 3:
                continue
            step = small[5] - middle[5]
            if not 4 <= abs(step) <= 9:
                continue
            long_y = middle[5] - step
            long_width = middle[2] * 1.4
            cx = (middle[4] + small[4]) / 2
            left = max(0, round(cx - long_width / 2))
            right = min(red.shape[1], round(cx + long_width / 2))
            if right - left < 18:
                continue
            rows = red[max(0, round(long_y) - 2):min(red.shape[0], round(long_y) + 3), left:right]
            if rows.size == 0 or max(int(row.sum() / 255) for row in rows) < 0.75 * (right - left):
                continue
            y1 = min(small[1], middle[1], round(long_y) - 1)
            y2 = max(small[1] + small[3], middle[1] + middle[3], round(long_y) + 2)
            box = [float(left), float(y1), float(right), float(y2)]
            key = (round((left + right) / 8), round((y1 + y2) / 8))
            if key not in candidates:
                direction = -1 if step > 0 else 1
                candidates[key] = (box, [float(cx), float(long_y + direction * 20)])

    short_opened = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 4), np.uint8))
    short_contours, _ = cv2.findContours(short_opened, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
    tiny_lines = []
    for contour in short_contours:
        x, y, width, height = cv2.boundingRect(contour)
        if 4 <= width <= 9 and 1 <= height <= 4:
            tiny_lines.append((x + width / 2, y + height / 2, y, height))

    for third in lines:
        if not 14 <= third[2] <= 22:
            continue
        for cx, tiny_y, top, tiny_height in tiny_lines:
            if abs(cx - third[4]) > 2:
                continue
            step = tiny_y - third[5]
            if not 4 <= abs(step) <= 9:
                continue
            long_y = third[5] - 2 * step
            if not (_has_bar_at(red, cx, third[5] - step, third[2] * 1.65)
                    and _has_bar_at(red, cx, long_y, third[2] * 2.3)):
                continue
            left = round(cx - third[2] * 2.3 / 2)
            right = round(cx + third[2] * 2.3 / 2)
            y1 = min(top, round(long_y) - 1)
            y2 = max(top + tiny_height, round(long_y) + 2)
            box = [float(left), float(y1), float(right), float(y2)]
            key = (round((left + right) / 8), round((y1 + y2) / 8))
            if key not in candidates:
                direction = -1 if step > 0 else 1
                candidates[key] = (box, [float(cx), float(long_y + direction * 20)])
    return list(candidates.values())


def _horizontal_ground_boxes(red):
    return [box for box, _ in _horizontal_ground_candidates(red)]


def augment_ground_symbols(rgb, detections, near=45.0):
    """Correct a nearby OCR ground box, or add a newly visible ground symbol."""
    red = _red_mask(rgb).astype(np.uint8) * 255
    candidates = _horizontal_ground_candidates(red)
    height = red.shape[0]
    rotated = cv2.rotate(red, cv2.ROTATE_90_CLOCKWISE)
    candidates.extend((
        [box[1], height - box[2], box[3], height - box[0]],
        [tip[1], height - tip[0]],
    ) for box, tip in _horizontal_ground_candidates(rotated))
    occupied = [item for item in detections if item.get("type") == "gnd"]
    added_ids = set()
    added = 0
    for box, tip in sorted(candidates, key=lambda item: (item[0][1], item[0][0])):
        centre = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        closest = min(occupied,
                      key=lambda item: math.dist(centre, item["centre"]),
                      default=None)
        match_radius = 12.0 if closest is not None and id(closest) in added_ids else near
        if closest is not None and math.dist(centre, closest["centre"]) <= match_radius:
            closest["output_bbox"] = box
            closest["power_tip"] = tip
            continue
        added += 1
        item = {
            "designator": f"∅{20000 + added}", "type": "gnd",
            "bbox": box, "output_bbox": box, "centre": centre,
            "power_tip": tip,
            "orientation": "power", "text_anchor": None,
            "name": None, "value": "GND", "pins": [], "score": 0.8,
        }
        detections.append(item)
        occupied.append(item)
        added_ids.add(id(item))
    return detections


def overlapping_ground_boxes(detections, min_extent):
    """Bodies that overlap into a wire-length stroke need clearing as one body."""
    boxes = [item["bbox"] for item in detections if item.get("type") == "gnd"]
    merged = []
    for index, a in enumerate(boxes):
        for b in boxes[index + 1:]:
            if min(a[2], b[2]) <= max(a[0], b[0]):
                continue
            if min(a[3], b[3]) <= max(a[1], b[1]):
                continue
            union = [min(a[0], b[0]), min(a[1], b[1]),
                     max(a[2], b[2]), max(a[3], b[3])]
            if max(union[2] - union[0], union[3] - union[1]) >= min_extent:
                merged.append(union)
    return merged
