"""Resolve signed/unsigned duplicates of one upward voltage arrow."""
import copy
import math
import re
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import raw_voltage_body_contact
from .power_arrow_evidence import arrow_body_candidates


def _caption_views(rgb, box):
    left, top, right, bottom = box
    height = bottom - top
    span = 2 * height
    patch = rgb[max(0, top - span + 2):top + 2,
                max(0, round((left + right) / 2) - span):
                round((left + right) / 2) + span].astype(np.int16)
    red, green, blue = np.moveaxis(patch, 2, 0)
    ink = (green - red > 18) & (blue - red > 18) & (abs(green - blue) < 26)
    y, x = np.where(ink)
    if not len(x) or min(x.min(), y.min()) == 0 or x.max() == ink.shape[1] - 1:
        return []
    glyphs = np.where(ink[y.min():y.max() + 1, x.min():x.max() + 1], 0, 255).astype(np.uint8)
    views = []
    for scale in (4, 6):
        view = cv2.resize(glyphs, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        view = cv2.copyMakeBorder(view, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        views.append(cv2.cvtColor(view, cv2.COLOR_GRAY2RGB))
    return views


def remove_duplicate_voltage_arrows(output, rgb, origin, recognize, *, box_origin=None):
    """Drop an unsigned duplicate only with shared geometry and exact caption evidence."""
    box_origin = origin if box_origin is None else box_origin
    parts = output["components"]
    groups = {nid: parse_hypergraph(net["hyperGraph"], parts)
              for nid, net in output["nets"].items()}
    occurrences = Counter(term for group in groups.values() for term in group)
    candidates = []
    for nid, group in groups.items():
        refs = [term.rsplit(".", 1)[0] for term in group
                if parts[term.rsplit(".", 1)[0]]["type"] == "v"]
        if len(refs) != 2:
            continue
        unsigned, signed = sorted(refs, key=lambda ref: parts[ref].get("value") or "", reverse=True)
        value = parts[unsigned].get("value")
        if not isinstance(value, str) or not re.fullmatch(r"\d{1,3}(?:\.\d{1,3})?V", value):
            continue
        if parts[signed].get("value") != "+" + value:
            continue
        pins = [output["pins"].get(ref, {}) for ref in (unsigned, signed)]
        if any(set(group) != {"pin_1"} for group in pins):
            continue
        if any(occurrences[ref + ".1"] != 1 or ref + ".1" not in group
               for ref in (unsigned, signed)):
            continue
        points = [(p["pin_1"]["point"]["x"], origin - p["pin_1"]["point"]["y"]) for p in pins]
        if math.dist(*points) <= 1:
            candidates.append((nid, unsigned, signed, points))
    if not candidates:
        return output, []
    arrows = [body for body in arrow_body_candidates(rgb) if body["rotation"] == 0]
    plans = []
    for nid, unsigned, signed, points in candidates:
        boxes = []
        for ref in (unsigned, signed):
            a, b, c, d = parts[ref]["bbox"]
            boxes.append((a, box_origin - d, c, box_origin - b))
        nearby = []
        for body in arrows:
            a, b, c, d = body["bbox"]
            overlaps = sum(min(c, x2) > max(a, x1) and min(d, y2) > max(b, y1)
                           for x1, y1, x2, y2 in boxes)
            if overlaps:
                nearby.append((body, overlaps))
        if len(nearby) != 1 or nearby[0][1] != len(boxes):
            continue
        body, _ = nearby[0]
        contact = raw_voltage_body_contact(rgb, body, measured_green_contact=True)
        if not contact or any(math.dist(p, contact["point"]) > 2 for p in points):
            continue
        views = _caption_views(rgb, body["bbox"])
        if not views:
            continue
        readings = recognize(views)
        if len(readings) == 2 and all(r["text"] == parts[signed]["value"] and r["score"] >= .98
                                      for r in readings):
            plans.append({"net": nid, "removed": unsigned, "retained": signed})
    if not plans:
        return output, []
    result = copy.deepcopy(output)
    for row in plans:
        ref, nid = row["removed"], row["net"]
        del result["components"][ref]
        del result["pins"][ref]
        result["nets"][nid]["hyperGraph"] = "(" + ",".join(
            term for term in groups[nid] if term != ref + ".1") + ")"
    return result, plans
