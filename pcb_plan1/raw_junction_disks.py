"""Recognize isolated filled red disks; no connectivity or repair authority."""
import math

import cv2
import numpy as np


def raw_junction_disks(red):
    mask = red.astype(np.uint8)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    disks = {}
    for label, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not (6 <= width <= 18 and 6 <= height <= 18 and .8 <= width / height <= 1.25):
            continue
        if not (0 < x and 0 < y and x + width < mask.shape[1] and y + height < mask.shape[0]):
            continue
        fill = area / (width * height)
        if not .6 <= fill <= .92:
            continue
        centre = centres[label]
        if math.dist(centre, (x + (width - 1) / 2, y + (height - 1) / 2)) > 1:
            continue
        component = (labels[y:y + height, x:x + width] == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            continue
        perimeter = cv2.arcLength(contours[0], True)
        circularity = 4 * math.pi * cv2.contourArea(contours[0]) / max(perimeter ** 2, 1)
        if circularity < .7:
            continue
        disks[label] = {"bbox": [int(x), int(y), int(x + width), int(y + height)],
                        "centre": centre.tolist(), "fill": float(fill),
                        "circularity": circularity}
    return labels, disks


def observe_red_t_junctions(red, green):
    """Measure three continuous green arms entering an isolated filled disk."""
    from .short_wire_review import raw_colour_connected

    labels, disks = raw_junction_disks(red)
    height, width = labels.shape
    nodes = []
    for label, disk in disks.items():
        x, y = map(round, disk["centre"])
        a, b, c, d = disk["bbox"]
        radius = math.ceil(max(c - a, d - b) / 2)
        reach = radius + 7
        pad = reach + 2
        if not (pad <= x < width - pad and pad <= y < height - pad):
            continue
        window = np.s_[y-pad:y+pad+1, x-pad:x+pad+1]
        core = labels[window] == label
        wire = green[window].astype(bool)
        arms = []
        ambiguous = False
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            offsets = range(radius + 2, reach + 1)
            support = [any(wire[pad + dy*t + dx*k, pad + dx*t - dy*k]
                           for k in (-1, 0, 1)) for t in offsets]
            if not any(support):
                if any(wire[pad + dy*t + dx*k, pad + dx*t - dy*k]
                       for t in range(1, radius + 2) for k in (-1, 0, 1)):
                    ambiguous = True
                    break
                continue
            end = [pad + dx*reach, pad + dy*reach]
            if not all(support) or not raw_colour_connected(core, wire, ([pad, pad], end)):
                ambiguous = True
                break
            arms.append([dx, dy])
        if not ambiguous and len(arms) == 3:
            nodes.append(dict(point=[x, y], arms=arms, bbox=disk["bbox"]))
    return nodes


def attached_junction_centre(red, green, point, *, radii=None):
    """Validate a filled circular core even when a thin red lead is attached."""
    if radii is None:
        radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    px, py = point
    candidates = []
    for y in range(max(15, round(py) - 9), min(red.shape[0] - 15, round(py) + 10)):
        for x in range(max(15, round(px) - 9), min(red.shape[1] - 15, round(px) + 10)):
            radius = float(radii[y, x])
            if not 3 <= radius <= 9 or math.dist((x, y), point) > radius + 2:
                continue
            if radius < float(radii[y - 1:y + 2, x - 1:x + 2].max()):
                continue
            step = max(3, math.floor(radius - .5))
            ring = [(round(x + step * math.cos(a)), round(y + step * math.sin(a)))
                    for a in np.arange(16) * (2 * math.pi / 16)]
            if sum(bool(red[yy, xx]) for xx, yy in ring) < 13:
                continue
            corners = [(x + dx * r, y + dy * r) for dx, dy in
                       ((-1, -1), (-1, 1), (1, -1), (1, 1)) for r in (step, step + 2)]
            if sum(bool(red[yy, xx]) for xx, yy in corners) > 2:
                continue
            continuation = any(sum(bool(green[y + dy * r - 1:y + dy * r + 2,
                                              x + dx * r - 1:x + dx * r + 2].any())
                                   for r in (math.ceil(radius) + 2, math.ceil(radius) + 4)) >= 1
                               for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
            if continuation:
                candidates.append((radius, -math.dist((x, y), point), x, y))
    if not candidates:
        return None
    best = max(candidates)
    if any(c[0] >= best[0] - .5 and math.dist(c[2:], best[2:]) > 4 for c in candidates):
        return None
    return {"point": [float(best[2]), float(best[3])], "core_radius": best[0]}
