"""Ground triangles supported by a literal label and a complete visible stem."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask


def _stem_contact(red, green, center, outward, width):
    dx, dy = outward
    # Quantize the face once: rounding successive half-pixel positions skips rows.
    center = [math.floor(v) if direction < 0 else math.ceil(v) if direction > 0 else round(v)
              for v, direction in zip(center, outward)]
    half = math.ceil(width / 2)
    narrow = 0
    for step in range(1, 65):
        x, y = round(center[0] + step * dx), round(center[1] + step * dy)
        if not half + 1 <= x < red.shape[1] - half - 1 or not half + 1 <= y < red.shape[0] - half - 1:
            return None
        profile = red[y - half:y + half + 1, x] if dx else red[y, x - half:x + half + 1]
        ink = np.flatnonzero(profile)
        if not len(ink):
            if narrow < 2:
                return None
            yy, xx = np.where(green[y - 1:y + 2, x - 1:x + 2])
            choices = [(int(a + x - 1), int(b + y - 1)) for b, a in zip(yy, xx)]
            if not choices:
                return None
            return list(min(choices, key=lambda p: (math.dist(p, (x, y)), p)))
        if np.any(np.diff(ink) > 1) or abs(float(np.median(ink)) - half) > 1.5:
            return None
        if len(ink) <= 5:
            narrow += 1
        elif narrow:
            return None
    return None


def triangle_ground_candidates(rgb):
    red = _red_mask(rgb)
    p = rgb.astype("int16")
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    contours, hierarchy = cv2.findContours(red.astype("uint8"), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    if hierarchy is None:
        return result
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] < 0 or not 10 <= cv2.contourArea(contour) <= 1500:
            continue
        polygon = cv2.approxPolyDP(contour, .06 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(polygon) != 3:
            continue
        options = []
        for k in range(3):
            a, b, apex = polygon[k], polygon[(k + 1) % 3], polygon[(k + 2) % 3]
            axis = 0 if abs(int(a[1]) - int(b[1])) <= 1 else 1 if abs(int(a[0]) - int(b[0])) <= 1 else None
            if axis is None:
                continue
            width = abs(int(a[axis]) - int(b[axis]))
            normal = 1 - axis
            center = [(float(a[i]) + float(b[i])) / 2 for i in range(2)]
            depth = float(apex[normal]) - center[normal]
            if not (6 <= width <= 70 and .3 * width <= abs(depth) <= width and
                    abs(float(apex[axis]) - center[axis]) <= .2 * width):
                continue
            outward = [0, 0]
            outward[normal] = -1 if depth > 0 else 1
            options.append((center, outward, width))
        if len(options) != 1:
            continue
        center, outward, width = options[0]
        contact = _stem_contact(red, green, center, outward, width)
        if contact is None:
            continue
        left, top = polygon.min(axis=0)
        right, bottom = polygon.max(axis=0)
        result.append({"bbox": [float(left - 2), float(top - 2), float(right + 2), float(bottom + 2)],
                       "contact": [float(v) for v in contact], "outward": outward,
                       "base_center": center, "width": width})
    return result


def refine_triangle_grounds(detections, rgb):
    """Refine existing, uniquely labelled GND candidates; never create identities."""
    result = copy.deepcopy(detections)
    candidates = triangle_ground_candidates(rgb)
    matches = []
    for index, item in enumerate(detections):
        text = item.get("text_anchor") or {}
        if (item.get("type") != "gnd" or item.get("pins") or item.get("power_tip") is not None or
                str(text.get("text", "")).strip().upper() != "GND" or text.get("score", 0) < .85):
            continue
        box = text["bbox"]
        tc = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        options = []
        for ci, candidate in enumerate(candidates):
            a, b, c, d = candidate["bbox"]
            center = [(a + c) / 2, (b + d) / 2]
            dx, dy = candidate["outward"]
            offset = [tc[i] - center[i] for i in range(2)]
            away = -(offset[0] * dx + offset[1] * dy)
            across = abs(offset[0] * dy - offset[1] * dx)
            gap = math.hypot(max(a - box[2], box[0] - c, 0), max(b - box[3], box[1] - d, 0))
            if away <= 0 or across > candidate["width"] or gap > 2 * candidate["width"]:
                continue
            if any(other != index and obj.get("type") not in ("gnd", "v") and
                   obj["bbox"][0] <= center[0] <= obj["bbox"][2] and
                   obj["bbox"][1] <= center[1] <= obj["bbox"][3]
                   for other, obj in enumerate(detections)):
                continue
            options.append(ci)
        if len(options) == 1:
            matches.append((index, options[0]))
    claims = Counter(ci for _, ci in matches)
    updates = []
    for index, ci in matches:
        if claims[ci] != 1:
            continue
        evidence = candidates[ci]
        item = result[index]
        item["bbox"] = list(evidence["bbox"])
        item["centre"] = [(item["bbox"][0] + item["bbox"][2]) / 2,
                          (item["bbox"][1] + item["bbox"][3]) / 2]
        item["power_tip"] = list(evidence["contact"])
        item["pins"] = [{"number": 1, "name": "Pin1", "point": list(evidence["contact"])}]
        updates.append({"designator": item["designator"], "evidence": evidence})
    return result, {"updates": updates, "candidate_count": len(candidates)}
