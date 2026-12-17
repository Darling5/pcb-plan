"""Measure independent straight capacitor plates and their raw lead contacts."""
import math
import re
from collections import Counter

import cv2
import numpy as np

from .capacitor_geometry import find_capacitor_plates
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project
from .wire_refinement import contact_colour_supported
from .hollow_led_geometry import short_ink_transition


def capacitor_contact_models(rgb, *, allow_plate_join_flare=False):
    if not isinstance(allow_plate_join_flare, bool):
        raise ValueError('Plate join flare mode must be boolean')
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), connectivity=8)
    models = []
    for plate in find_capacitor_plates(rgb):
        a, b, c, d = plate["bbox"]
        vertical = plate["orientation"] == "v"
        axis, cross = (1, 0) if vertical else (0, 1)
        span = c - a if vertical else d - b
        contacts, bodies, regions, used = [], [], [], set()
        for boundary, direction in zip((b, d) if vertical else (a, c), (-1, 1)):
            centre = [*plate["centre"]]
            centre[axis] = boundary
            x, y = map(round, centre)
            values = set(np.unique(labels[max(0, y - 2):y + 3, max(0, x - 2):x + 3])) - {0}
            choices = []
            for label in values:
                xx, yy, width, height, _ = map(int, stats[label])
                component = labels[yy:yy + height, xx:xx + width] == label
                view = component if vertical else component.T
                along_origin, cross_origin = (yy, xx) if vertical else (xx, yy)
                across = view.shape[1]
                if not .75 * span <= across <= 1.4 * span:
                    continue
                profile = view.sum(axis=1)
                bars = np.flatnonzero(profile >= .75 * across)
                if (not len(bars) or bars[-1] - bars[0] + 1 != len(bars) or len(bars) > 5
                        or abs(along_origin + float(np.median(bars)) - boundary) > 4):
                    continue
                # The gap-facing side cannot continue into another body.
                inner = view[bars[-1] + 1:] if direction < 0 else view[:bars[0]]
                if inner.any():
                    continue
                stem = view[:bars[0]] if direction < 0 else view[bars[-1] + 1:]
                if len(stem) < 3:
                    continue
                counts = stem.sum(axis=1)
                narrow = (counts >= 1) & (counts <= 5)
                if not narrow.all():
                    join = len(stem)-1 if direction < 0 else 0
                    neighbor = join-1 if direction < 0 else 1
                    # Only one body-adjacent slice may gain one antialias pixel.
                    if not (allow_plate_join_flare and counts[join] == 6
                            and counts[join] == counts[neighbor]+1
                            and np.delete(narrow, join).all()
                            and not np.any(np.diff(np.flatnonzero(stem[join])) > 1)):
                        continue
                centres = [float(np.flatnonzero(row).mean()) for row in stem]
                mid = float(np.median(centres))
                if max(abs(v - mid) for v in centres) > 2:
                    continue
                along = along_origin if direction < 0 else along_origin + len(view) - 1
                point = [cross_origin + mid, along] if vertical else [along, cross_origin + mid]
                body = list(point)
                body[axis] = along_origin + int(bars[0] if direction < 0 else bars[-1])
                exits = []
                for step in (1, 2, 3):
                    for offset in (-1, 0, 1):
                        q = list(point)
                        q[axis] += direction * step
                        q[cross] += offset
                        gx, gy = map(round, q)
                        if (0 <= gx < rgb.shape[1] and 0 <= gy < rgb.shape[0] and green[gy, gx]
                                and (raw_colour_connected(red, green, [point, q])
                                     or short_ink_transition(rgb, point, q))):
                            exits.append(q)
                if exits:
                    choices.append((label, point, body))
            if len(choices) != 1 or choices[0][0] in used:
                break
            label, point, body = choices[0]
            used.add(label)
            contacts.append(point)
            bodies.append(body)
            inner = list(point)
            inner[axis] += -direction
            regions.append([math.floor(min(inner[0], body[0])) - (2 if vertical else 0),
                            math.floor(min(inner[1], body[1])) - (0 if vertical else 2),
                            math.ceil(max(inner[0], body[0])) + (3 if vertical else 1),
                            math.ceil(max(inner[1], body[1])) + (1 if vertical else 3)])
        if len(contacts) != 2 or abs(contacts[0][cross] - contacts[1][cross]) > 3:
            continue
        x1, y1, x2, y2 = math.floor(a), math.floor(b), math.ceil(c) + 1, math.ceil(d) + 1
        if green[y1:y2, x1:x2].any():
            continue
        if any(green[max(0, q[1]):q[3], max(0, q[0]):q[2]].any() for q in regions):
            continue
        models.append({"kind": "independent_capacitor_plate_contacts", "body_bbox": [a, b, c, d],
                       "orientation": plate["orientation"], "centre": plate["centre"],
                       "contacts": contacts, "lead_segments": list(zip(bodies, contacts)),
                       "regions": [[x1, y1, x2, y2], *regions]})
    return models


def plan_capacitor_contacts(rgb, detections, junctions):
    report = {"updates": [], "rejected": [], "preserved": []}
    if junctions is None:
        report["rejected"].append({"reason": "missing_junction_snapshot"})
        return report
    models = capacitor_contact_models(rgb)
    counts = Counter(d["designator"] for d in detections)
    eligible = []
    for item in detections:
        anchor = item.get("text_anchor") or {}
        score = anchor.get("score", 0)
        if (item["type"] == "c" and counts[item["designator"]] == 1
                and re.fullmatch(r"C\d+", item["designator"])
                and anchor.get("text", "").strip() == item["designator"]
                and isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(score) and score >= .9 and len(item.get("pins", [])) == 2
                and len({str(p["number"]) for p in item["pins"]}) == 2):
            eligible.append(item)
    matches = {d["designator"]: [i for i, m in enumerate(models)
        if m["body_bbox"][0] <= d["centre"][0] <= m["body_bbox"][2]
        and m["body_bbox"][1] <= d["centre"][1] <= m["body_bbox"][3]] for d in eligible}
    claims = Counter(i for values in matches.values() for i in values)
    barriers = [j["point"] for j in junctions if j.get("connected") is False]
    known = [(d["designator"], p["point"]) for d in detections for p in d.get("pins", [])]
    red = _red_mask(rgb)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    for item in eligible:
        cid = item["designator"]
        choices = matches[cid]
        if len(choices) != 1 or claims[choices[0]] != 1:
            continue
        model = models[choices[0]]
        a, b, c, d = model["body_bbox"]
        if any(other["designator"] != cid and min(c, other["bbox"][2]) > max(a, other["bbox"][0])
               and min(d, other["bbox"][3]) > max(b, other["bbox"][1]) for other in detections):
            report["rejected"].append({"component": cid, "reason": "body_has_other_owner"})
            continue
        segments = model["lead_segments"]
        if (any(project(q, s)[0] <= 2 for q in barriers for s in segments)
                or any(owner != cid and project(q, s)[0] <= 2 for owner, q in known for s in segments)):
            report["rejected"].append({"component": cid, "reason": "blocked_or_competing_lead"})
            continue
        axis = 1 if model["orientation"] == "v" else 0
        ordered = sorted(item["pins"], key=lambda pin: pin["point"][axis])
        if any(project(pin["point"], segment)[0] > 3 for pin, segment in zip(ordered, segments)):
            report["rejected"].append({"component": cid, "reason": "ambiguous_existing_pin_side"})
            continue
        points, preserved = {}, []
        for pin, contact in zip(ordered, model["contacts"]):
            x, y = pin["point"]
            origin = rgb.shape[0]
            outward = [2 * x - item["centre"][0], 2 * y - item["centre"][1]]
            supported = contact_colour_supported(red, green, {"x": x, "y": origin - y},
                {"x": outward[0], "y": origin - outward[1]}, origin)
            px, py = round(x), round(y)
            same_transition = (0 <= px < rgb.shape[1] and 0 <= py < rgb.shape[0]
                and green[max(0, py - 1):py + 2, max(0, px - 1):px + 2].any()
                and short_ink_transition(rgb, pin["point"], contact))
            supported = supported or same_transition
            number = str(pin["number"])
            points[number] = list(pin["point"] if supported else contact)
            if supported:
                preserved.append(number)
        if len(preserved) == 2 or all(math.dist(p["point"], points[str(p["number"])]) <= .5
                                      for p in item["pins"]):
            report["preserved"].append(cid)
            continue
        report["updates"].append({"component": cid, "evidence": model, "points": points,
            "preserved_pin_numbers": preserved, "lead_segments": segments, "regions": model["regions"]})
    return report


def rebuild_capacitor_contacts(rgb, texts, detections, components, pins, pin_points, boxes,
                               baseline, wire_settings, extraction_options, topology_settings):
    from .resistor_contact_geometry import rebuild_contact_points
    review = plan_capacitor_contacts(rgb, detections, baseline["junctions"])
    return rebuild_contact_points(rgb, texts, detections, components, pins, pin_points, boxes,
                                  baseline, wire_settings, extraction_options, topology_settings, review,
                                  preserve_all_members=True)
