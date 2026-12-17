"""Recognize outlined schematic net ports from image geometry and OCR labels."""
from __future__ import annotations

import re
import copy
import math
from collections import Counter

import cv2
import numpy as np


LABEL = re.compile(r"[A-Z][A-Z0-9_+/-]{1,19}")
SUPPLY_LABELS = {"GND", "VCC", "VDD"}


def _runs(values):
    groups = []
    for value in values:
        if not groups or value > groups[-1][-1] + 1:
            groups.append([value])
        else:
            groups[-1].append(value)
    return [group for group in groups if len(group) >= 12]


def _refine(mask, box, side):
    x1, y1, x2, y2 = box
    crop = mask[y1:y2, x1:x2]
    along_x = side in ("left", "right")
    values = []
    for offset in range(crop.shape[1 if along_x else 0]):
        line = crop[:, offset] if along_x else crop[offset, :]
        ink = np.flatnonzero(line)
        if len(ink) and ink[-1] - ink[0] >= 8:
            values.append(offset + (x1 if along_x else y1))
    groups = _runs(values)
    if not groups:
        return None
    group = (groups[-1] if side in ("left", "top") else groups[0])
    if along_x:
        return [group[0], y1, group[-1] + 1, y2]
    return [x1, group[0], x2, group[-1] + 1]


def _search_boxes(mask, text, min_area):
    height, width = mask.shape
    a, b, c, d = map(int, text["bbox"])
    sides = ("top", "bottom") if d - b > c - a else ("left", "right")
    for side in sides:
        if side == "left":
            x1, y1, x2, y2 = max(0, a - 110), max(0, b - 25), min(width, a + 10), min(height, d + 25)
        elif side == "right":
            x1, y1, x2, y2 = max(0, c - 10), max(0, b - 25), min(width, c + 110), min(height, d + 25)
        elif side == "top":
            x1, y1, x2, y2 = max(0, a - 18), max(0, b - 110), min(width, c + 18), min(height, b + 10)
        else:
            x1, y1, x2, y2 = max(0, a - 18), max(0, d - 10), min(width, c + 18), min(height, d + 110)
        contours, _ = cv2.findContours(mask[y1:y2, x1:x2], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < min_area or not (15 <= w <= 120 and 15 <= h <= 120):
                continue
            if side in ("left", "right") and w / h < 1.75:
                continue
            if side in ("top", "bottom") and h / w < 1.75:
                continue
            box = [x + x1, y + y1, x + x1 + w, y + y1 + h]
            gap = (a - box[2] if side == "left" else box[0] - c if side == "right"
                   else b - box[3] if side == "top" else box[1] - d)
            if -15 <= gap <= 25:
                refined = _refine(mask, box, side)
                if refined is not None:
                    yield side, refined, float(cv2.contourArea(contour))


def _resistor_body_owners(rgb, existing):
    from .resistor_contact_geometry import rectangular_resistor_contacts

    counts = Counter(item.get("designator") for item in existing)
    owners = []
    for item in existing:
        cid, anchor = item.get("designator"), item.get("text_anchor") or {}
        if (item.get("type") != "r" or not cid or counts[cid] != 1 or
                anchor.get("text", "").strip().upper() != cid.upper() or
                float(anchor.get("score", 0)) < .9):
            continue
        a, b, c, d = item["bbox"]
        x, y = item.get("centre", [(a + c) / 2, (b + d) / 2])
        radius = 2 * max(c - a, d - b)
        model = rectangular_resistor_contacts(rgb, [x, y],
                                               [x - radius, y - radius, x + radius, y + radius])
        if model is not None:
            owners.append({"component": cid, "body_bbox": model["body_bbox"], "evidence": model})
    return owners


def _same_body(box, body):
    a, b, c, d = box
    x, y, z, w = body
    # The port box is the outer stroke; resistor evidence bounds its inner hole.
    return (a <= x < z <= c and b <= y < w <= d and
            max(x - a, y - b, c - z, d - w) <= 3)


def detect_net_ports(rgb, texts, existing, *, exclusive_resistor_bodies=False, ownership_review=None):
    """Find visible ports only; no GT annotations or case identifiers are used."""
    from .power import _red_mask
    from .segment import classify_designator

    mask = (_red_mask(rgb).astype(np.uint8) * 255)
    owners = _resistor_body_owners(rgb, existing) if exclusive_resistor_bodies else []
    if ownership_review is not None:
        ownership_review.update({"enabled": exclusive_resistor_bodies, "suppressed": [],
                                 "proven_resistor_bodies": owners})
    candidates = []
    for text in texts:
        label = text["text"].strip().upper()
        if label in SUPPLY_LABELS or not LABEL.fullmatch(label) or classify_designator(label):
            continue
        cx = (text["bbox"][0] + text["bbox"][2]) / 2
        cy = (text["bbox"][1] + text["bbox"][3]) / 2
        if any(item["type"] == "box" and
               item["bbox"][0] - 2 <= cx <= item["bbox"][2] + 2 and
               item["bbox"][1] - 2 <= cy <= item["bbox"][3] + 2 for item in existing):
            continue
        min_area = 100 if label.endswith(("+", "-")) else 500
        options = sorted(_search_boxes(mask, text, min_area), key=lambda item: item[2], reverse=True)
        if not options:
            continue
        side, box, area = options[0]
        matches = [owner for owner in owners if _same_body(box, owner["body_bbox"])]
        if len(matches) == 1:
            if ownership_review is not None:
                ownership_review["suppressed"].append({"label": label, "box": box,
                                                       "owner": matches[0]["component"]})
            continue
        candidates.append((label, side, box, text, area))

    # Local aliases carry an ordinal suffix only when the same printed label
    # appears on more than one distinct port.
    counts = {}
    detections = []
    for label, side, box, text, area in sorted(candidates, key=lambda item: (-item[2][0], item[2][1])):
        counts[label] = counts.get(label, 0) + 1
        designator = label if counts[label] == 1 else f"{label}_{counts[label]}"
        horizontal = side in ("left", "right")
        length = box[2] - box[0] if horizontal else box[3] - box[1]
        lead = 25.0 if length >= 60 else 0.0
        px = (box[0] - lead if side == "left" else box[2] + lead if side == "right"
              else (box[0] + box[2]) / 2)
        py = (box[1] - lead if side == "top" else box[3] + lead if side == "bottom"
              else (box[1] + box[3]) / 2)
        port_type = "net_output" if label.startswith(("VOUT", "OUT")) else "net_input"
        detections.append({
            "designator": designator, "type": port_type,
            "bbox": [float(v) for v in box],
            "centre": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
            "orientation": side, "text_anchor": text,
            "name": designator, "value": label,
            "pins": [{"number": 1, "name": "OUT" if port_type == "net_output" else "IN",
                      "point": [float(px), float(py)]}],
            "score": float(text.get("score", 0.0)),
        })
    return detections


def _visible_port_stem(rgb, box, point, segments):
    """Measure a straight stem; do not interpret disks, NC marks or broad tails."""
    from .direct_contact_review import body_end, connected_red_contact
    from .power import _red_mask, voltage_body_contact

    face = body_end(point, box)
    if face is None:
        return None
    length = math.dist(point, face)
    dx, dy = round((point[0] - face[0]) / length), round((point[1] - face[1]) / length)
    red = _red_mask(rgb)
    half = max(3, math.ceil((box[3] - box[1] if dx else box[2] - box[0]) / 2))
    if half > 60:
        return None
    thin, pixels = False, []
    for step in range(1, 61):
        x, y = round(face[0] + step * dx), round(face[1] + step * dy)
        if not half <= x < red.shape[1] - half or not half <= y < red.shape[0] - half:
            return None
        profile = red[y - half:y + half + 1, x] if dx else red[y, x - half:x + half + 1]
        occupied = np.flatnonzero(profile)
        if not len(occupied):
            break
        if np.any(np.diff(occupied) > 1) or abs(float(np.median(occupied)) - half) > 2:
            return None
        narrow = len(occupied) <= 5
        if thin and not narrow:
            return None
        thin = thin or narrow
        if narrow:
            pixels.extend([[x, int(y - half + p)] if dx else [int(x - half + p), y] for p in occupied])
    else:
        return None
    if len(pixels) < 6:
        return None
    a, b = min(p[0] for p in pixels), min(p[1] for p in pixels)
    c, d = max(p[0] for p in pixels) + 1, max(p[1] for p in pixels) + 1
    rotation = {(0, 1): 0, (-1, 0): 1, (0, -1): 2, (1, 0): 3}[(dx, dy)]
    stem = {"bbox": [a, b, c, d], "rotation": rotation,
            "red_pixels": int(red[b:d, a:c].sum())}
    contact = voltage_body_contact(rgb, stem, segments)
    if contact is None or not connected_red_contact(red, contact["point"], box, contact["point"], box):
        return None
    return {"contact": contact, "stem": stem,
            "owned_bbox": [min(box[0], a), min(box[1], b), max(box[2], c), max(box[3], d)]}


def refine_visible_port_contacts(output, rgb, y_origin, *, junctions=None, max_changes=8):
    """Project existing port contacts and wire ends together, never change membership."""
    from .edarace_bridge import parse_hypergraph
    from .power import _red_mask, _voltage_projection_plan
    from .topology import project

    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError("Port contact budget must be an integer in [0,32]")
    if junctions is None or max_changes == 0:
        return copy.deepcopy(output), {"coordinate_system": "image_top_left", "committed": [],
                                      "rejected": [{"reason": "missing_context_or_zero_budget"}]}
    nodes = [list(j["point"]) if isinstance(j["point"], (list, tuple)) else
             [j["point"]["x"], j["point"]["y"]] for j in junctions]

    red = _red_mask(rgb)
    segments, locations, owners = [], [], {}
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net["hyperGraph"], output["components"]):
            owners.setdefault(ref, set()).add(nid)
        for eid, edge in net["edges"].items():
            segments.append([[p["x"], y_origin - p["y"]] for p in edge])
            locations.append((nid, eid))
    points = {(cid, key): [p["point"]["x"], y_origin - p["point"]["y"]]
              for cid, group in output["pins"].items() for key, p in group.items()}
    plans, rejected = [], []
    for cid, component in output["components"].items():
        if component["type"] not in {"net_input", "net_output", "net_short", "net_bidirection"}:
            continue
        if set(output["pins"].get(cid, {})) != {"pin_1"} or len(owners.get(cid + ".1", ())) != 1:
            continue
        nid = next(iter(owners[cid + ".1"]))
        a, b, c, d = component["bbox"]
        box = [a, y_origin - d, c, y_origin - b]
        evidence = _visible_port_stem(rgb, box, points[(cid, "pin_1")],
                                      [s for i, s in enumerate(segments) if locations[i][0] == nid])
        if evidence is None:
            continue
        others = [p for identity, p in points.items() if identity != (cid, "pin_1")]
        updates, reason = _voltage_projection_plan(red, {"bbox": evidence["owned_bbox"]},
                                                   evidence["contact"], segments, others)
        if reason or not updates or any(locations[u["wire"]][0] != nid for u in updates):
            rejected.append({"component": cid, "reason": reason or "no_unique_same_net_projection"})
            continue
        protected = False
        for update in updates:
            removed = [update["before"], update["after"]]
            if (math.dist(update["before"], points[(cid, "pin_1")]) > 2
                    or any(project(p, removed)[0] <= 2 for p in [*others, *nodes])
                    or any(i != update["wire"] and any(project(p, removed)[0] <= 2 for p in s)
                           for i, s in enumerate(segments))):
                protected = True
                break
        if protected:
            rejected.append({"component": cid, "reason": "protected_contact_or_junction"})
            continue
        plans.append({"component": cid, "point": evidence["contact"]["point"],
                      "before": list(points[(cid, "pin_1")]), "updates": updates, "evidence": evidence})
    if len(plans) > max_changes:
        return copy.deepcopy(output), {"coordinate_system": "image_top_left", "committed": [],
                                      "rejected": [{"reason": "port_contact_budget_exceeded"}]}
    claims = {}
    for plan in plans:
        for u in plan["updates"]:
            claims.setdefault((u["wire"], u["end"]), []).append(plan["component"])
    result = copy.deepcopy(output)
    committed = []
    for plan in plans:
        cid = plan["component"]
        if any(len(claims[(u["wire"], u["end"])]) != 1 for u in plan["updates"]):
            rejected.append({"component": cid, "reason": "competing_projection_owners"})
            continue
        x, y = plan["point"]
        result["pins"][cid]["pin_1"]["point"] = {"x": x, "y": y_origin - y}
        for u in plan["updates"]:
            nid, eid = locations[u["wire"]]
            x, y = u["after"]
            result["nets"][nid]["edges"][eid][u["end"]] = {"x": x, "y": y_origin - y}
        committed.append(plan)
    return result, {"coordinate_system": "image_top_left", "committed": committed, "rejected": rejected}
