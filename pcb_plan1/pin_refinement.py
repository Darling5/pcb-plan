"""Align inferred IC pin tips to the visible red leads at a box edge."""
from __future__ import annotations

import copy
import math

import numpy as np

from .power import _red_mask


def _colour_transition_tip(red, green, box, point, side):
    edge = round(box[0] if side == "left" else box[2])
    direction = -1 if side == "left" else 1
    reach = min(80, max(48, round(abs(point[0] - edge)) + 28))
    xs = edge + direction * np.arange(1, reach + 1)
    if min(xs) < 0 or max(xs) >= red.shape[1]:
        return None
    rows = []
    for y in range(max(0, round(point[1]) - 14), min(red.shape[0], round(point[1]) + 15)):
        occupied = red[y, xs]
        starts = np.flatnonzero(occupied[:3])
        if not len(starts):
            continue
        start = int(starts[0])
        stops = np.flatnonzero(~occupied[start:])
        if not len(stops):
            if len(occupied) - start >= 8:
                rows.append((y, None))
            continue
        stop = start + int(stops[0])
        if stop - start < 8:
            continue
        rows.append((y, None))
        if stop + 10 >= len(xs):
            continue
        green_starts = np.flatnonzero(green[y, xs[stop:stop + 3]])
        if not len(green_starts):
            continue
        contact = stop + int(green_starts[0])
        if (green[y, xs[contact:contact + 8]].sum() < 7 or
                red[y, xs[contact:contact + 8]].sum() > 1):
            continue
        if red[max(0, y - 4):min(red.shape[0], y + 5), xs[stop - 3]].sum() > 5:
            continue
        rows[-1] = (y, float(xs[contact]))
    bands = []
    for row in rows:
        if not bands or row[0] > bands[-1][-1][0] + 1:
            bands.append([])
        bands[-1].append(row)
    if not bands:
        return None
    # Select the physical lead before filtering for green, including NC leads.
    bands.sort(key=lambda band: abs(float(np.median([p[0] for p in band])) - point[1]))
    distances = [abs(float(np.median([p[0] for p in band])) - point[1]) for band in bands[:2]]
    if len(distances) > 1 and distances[1] - distances[0] < 2:
        return None
    band = bands[0]
    valid = [p for p in band if p[1] is not None]
    if (len(band) > 5 or len(valid) < max(1, len(band) - 1) or
            max(p[1] for p in valid) - min(p[1] for p in valid) > 3):
        return None
    tip = (float(np.median([p[1] for p in valid])), float(np.median([p[0] for p in valid])))
    return tip if math.dist(point, tip) <= 22 else None


def refine_output_colour_transitions(output, rgb, y_origin):
    """Align existing IC contacts only at unique thin red-to-green transitions."""
    pixels = np.asarray(rgb).astype(np.int16)
    red = ((pixels[:, :, 0] > pixels[:, :, 1] + 25) &
           (pixels[:, :, 0] > pixels[:, :, 2] + 20) & (pixels[:, :, 0] > 60))
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 20) & (pixels[:, :, 1] > 60))
    proposals = []
    original_points = {(cid, number): (pin["point"]["x"], y_origin - pin["point"]["y"])
                       for cid, group in output["pins"].items() for number, pin in group.items()}
    for cid, component in output["components"].items():
        if component["type"] != "box":
            continue
        x1, y1, x2, y2 = component["bbox"]
        box = [x1, y_origin - y2, x2, y_origin - y1]
        if not all(math.isfinite(v) for v in box):
            continue
        for number, pin in output["pins"].get(cid, {}).items():
            point = (pin["point"]["x"], y_origin - pin["point"]["y"])
            if not all(math.isfinite(v) for v in point):
                continue
            x, y = point
            side = ("left" if x < box[0] and box[1] <= y <= box[3] else
                    "right" if x > box[2] and box[1] <= y <= box[3] else
                    "top" if y < box[1] and box[0] <= x <= box[2] else
                    "bottom" if y > box[3] and box[0] <= x <= box[2] else None)
            if side is None:
                continue
            if side in {"left", "right"}:
                tip = _colour_transition_tip(red, green, box, point, side)
            else:
                tip = _colour_transition_tip(red.T, green.T, [box[1], box[0], box[3], box[2]],
                                              (y, x), "left" if side == "top" else "right")
                tip = (tip[1], tip[0]) if tip is not None else None
            if tip is not None:
                proposals.append((cid, number, tip))
    changes = []
    for cid, number, tip in proposals:
        if any((cid, number) != (other_cid, other_number) and math.dist(tip, other) <= 5
               for other_cid, other_number, other in proposals):
            continue
        if any((cid, number) != identity and math.dist(tip, other) <= 5
               for identity, other in original_points.items()):
            continue
        pin = output["pins"][cid][number]
        target = {"x": tip[0], "y": float(y_origin - tip[1])}
        if target != pin["point"]:
            changes.append({"component": cid, "pin": number, "before": dict(pin["point"]), "after": target})
            pin["point"] = target
    return {"pins_moved": len(changes), "changes": changes}


def _junction_candidates(red, green, box, point, side, along_radius=8):
    angles = np.arange(16) * (2 * math.pi / 16)
    inner = np.rint(np.c_[np.cos(angles), np.sin(angles)] * 4).astype(int)
    rim = np.rint(np.c_[np.cos(angles), np.sin(angles)] * 5).astype(int)
    outer = np.array([(dx * r, dy * r) for dx, dy in
                      ((-1, -1), (-1, 1), (1, -1), (1, 1)) for r in (6, 8)])
    px, py = point
    edge = box[0] if side == "left" else box[2]
    direction = -1 if side == "left" else 1
    candidates = []
    for cy in range(max(13, round(py) - 8), min(red.shape[0] - 13, round(py) + 9)):
        for cx in range(max(13, round(px) - along_radius),
                        min(red.shape[1] - 13, round(px) + along_radius + 1)):
            if (math.dist((cx, cy), point) > along_radius + 1 or not red[cy, cx] or
                    not 8 <= direction * (cx - edge) <= 80):
                continue
            core = int(red[cy + inner[:, 1], cx + inner[:, 0]].sum())
            boundary = int(red[cy + rim[:, 1], cx + rim[:, 0]].sum())
            if core < 13 or boundary < 6 or red[cy + outer[:, 1], cx + outer[:, 0]].sum() > 1:
                continue
            continuation = any(sum(bool(green[cy + dy * r - 1:cy + dy * r + 2,
                                               cx + dx * r - 1:cx + dx * r + 2].any())
                                   for r in (8, 10, 12)) >= 2
                               for dx, dy in ((direction, 0), (0, -1), (0, 1)))
            if not continuation:
                continue
            left, right = sorted((round(edge), cx))
            # The disk must terminate a real red lead connected to this box.
            lead = red[cy - 1:cy + 2, left:right + 1].any(axis=0)
            if len(lead) < 8 or float(lead.mean()) < .85:
                continue
            candidates.append((core + boundary, -math.dist((cx, cy), point), (cx, cy)))
    return candidates


def _junction_centre(red, green, box, point, side, along_radius=8):
    candidates = _junction_candidates(red, green, box, point, side, min(8, along_radius))
    if not candidates and along_radius > 8:
        candidates = _junction_candidates(red, green, box, point, side, along_radius)
    if not candidates:
        return None
    best = max(candidates)
    if any(math.dist(best[2], candidate[2]) > 4 for candidate in candidates):
        return None
    return best[2]


def refine_output_junction_centres(output, rgb, y_origin, extended_search=False):
    """Use visible junction disks, not their outer red rim, as IC contacts."""
    red = _red_mask(rgb)
    pixels = np.asarray(rgb).astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 20) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 20))
    proposals = []
    for cid, component in output["components"].items():
        if component["type"] != "box":
            continue
        x1, y1, x2, y2 = component["bbox"]
        box = [x1, y_origin - y2, x2, y_origin - y1]
        for number, pin in output["pins"].get(cid, {}).items():
            point = (pin["point"]["x"], y_origin - pin["point"]["y"])
            x, y = point
            side = ("left" if x < box[0] and box[1] <= y <= box[3] else
                    "right" if x > box[2] and box[1] <= y <= box[3] else
                    "top" if y < box[1] and box[0] <= x <= box[2] else
                    "bottom" if y > box[3] and box[0] <= x <= box[2] else None)
            if side is None or not all(math.isfinite(v) for v in point):
                continue
            if side in {"left", "right"}:
                centre = _junction_centre(red, green, box, point, side,
                                          along_radius=20 if extended_search else 8)
            else:
                centre = _junction_centre(red.T, green.T, [box[1], box[0], box[3], box[2]],
                                          (y, x), "left" if side == "top" else "right",
                                          along_radius=20 if extended_search else 8)
                centre = (centre[1], centre[0]) if centre is not None else None
            if centre is not None:
                proposals.append((cid, number, centre))
    changes = []
    memberships = {}
    if extended_search:
        from .edarace_bridge import parse_hypergraph, split_ref
        for nid, net in output["nets"].items():
            for ref in parse_hypergraph(net.get("hyperGraph"), output["components"]):
                parsed = split_ref(ref, output["components"])
                if parsed is not None:
                    cid, number = parsed
                    memberships.setdefault((cid, "pin_" + number), set()).add(nid)

    def shared_contact(first_cid, first_number, second_cid, second_number):
        first = memberships.get((first_cid, first_number), set())
        second = memberships.get((second_cid, second_number), set())
        return (extended_search and first_cid != second_cid
                and len(first) == len(second) == 1 and first == second)

    for cid, number, centre in proposals:
        if any((cid, number) != (other_cid, other_number) and math.dist(centre, other) <= 4
               and not shared_contact(cid, number, other_cid, other_number)
               for other_cid, other_number, other in proposals):
            continue
        if any((cid, number) != (other_cid, other_number) and
               math.dist(centre, (other_pin["point"]["x"],
                                  y_origin - other_pin["point"]["y"])) <= 4
               and not shared_contact(cid, number, other_cid, other_number)
               for other_cid, group in output["pins"].items()
               for other_number, other_pin in group.items()):
            continue
        pin = output["pins"][cid][number]
        target = {"x": float(centre[0]), "y": float(y_origin - centre[1])}
        if target != pin["point"]:
            changes.append({"component": cid, "pin": number, "before": dict(pin["point"]),
                            "after": target})
            pin["point"] = target
    return {"pins_moved": len(changes), "changes": changes}


def _cross_lead_connected(red, box, centre, side):
    edge = round(box[0] if side == "left" else box[2])
    direction = -1 if side == "left" else 1
    x, y = map(round, centre)
    distance = direction * (x - edge)
    if not 12 <= distance <= 80 or not 1 <= y < red.shape[0] - 1:
        return False
    xs = list(range(edge + direction, x, direction))
    if not xs or min(xs) < 0 or max(xs) >= red.shape[1]:
        return False
    lead = red[y - 1:y + 2, xs].any(axis=0)
    prefix = 0
    for occupied in lead:
        if not occupied:
            break
        prefix += 1
    return prefix >= 8 and distance - prefix <= 10


def refine_output_no_connect_centres(output, rgb, y_origin):
    """Move existing IC contacts onto unambiguous, physically connected green crosses."""
    from .isolated_pin_review import no_connect_cross
    pixels = np.asarray(rgb).astype(np.int16)
    red = ((pixels[:, :, 0] > pixels[:, :, 1] + 25) &
           (pixels[:, :, 0] > pixels[:, :, 2] + 20) & (pixels[:, :, 0] > 60))
    proposals = []
    for cid, component in output["components"].items():
        if component["type"] != "box":
            continue
        x1, y1, x2, y2 = component["bbox"]
        box = [x1, y_origin - y2, x2, y_origin - y1]
        for number, pin in output["pins"].get(cid, {}).items():
            point = (pin["point"]["x"], y_origin - pin["point"]["y"])
            if not all(math.isfinite(value) for value in point):
                continue
            x, y = point
            side = ("left" if x < box[0] and box[1] <= y <= box[3] else
                    "right" if x > box[2] and box[1] <= y <= box[3] else
                    "top" if y < box[1] and box[0] <= x <= box[2] else
                    "bottom" if y > box[3] and box[0] <= x <= box[2] else None)
            if side is None:
                continue
            vertical = side in {"top", "bottom"}
            image = rgb.transpose(1, 0, 2) if vertical else rgb
            mask = red.T if vertical else red
            bounds = [box[1], box[0], box[3], box[2]] if vertical else box
            probe = (y, x) if vertical else point
            edge_side = ("left" if side == "top" else "right") if vertical else side
            centre = no_connect_cross(image, probe, search_radius=20, reject_ambiguous=True)
            if centre is None or not _cross_lead_connected(mask, bounds, centre, edge_side):
                continue
            centre = (centre[1], centre[0]) if vertical else centre
            proposals.append((cid, number, centre))
    changes = []
    for cid, number, centre in proposals:
        if any((cid, number) != (other_cid, other_number) and math.dist(centre, other) <= 5
               for other_cid, other_number, other in proposals):
            continue
        if any((cid, number) != (other_cid, other_number) and
               math.dist(centre, (pin["point"]["x"], y_origin - pin["point"]["y"])) <= 5
               for other_cid, group in output["pins"].items() for other_number, pin in group.items()):
            continue
        pin = output["pins"][cid][number]
        target = {"x": float(centre[0]), "y": float(y_origin - centre[1])}
        if pin["point"] != target:
            changes.append({"component": cid, "pin": number, "before": dict(pin["point"]),
                            "after": target})
            pin["point"] = target
    return {"pins_moved": len(changes), "changes": changes}


def measure_box_lead_tip(red, box, point, side, topology_safe=False):
    """Describe measurement quality separately from the legacy movement decision.

    A complete red lead is not external-contact authorization. The legacy return
    can accept a censored estimate; callers must not treat it as an observed end.
    """
    evidence = {}
    _lead_tip(red, box, point, side, topology_safe=topology_safe, evidence=evidence)
    return evidence


def _lead_tip(red, box, point, side, topology_safe=False, *, evidence=None):
    edge = round(box[0] if side == "left" else box[2])
    reach = 35 if topology_safe else max(35, min(80, round(abs(point["x"] - edge)) + 15))
    left = max(0, edge - reach) if side == "left" else edge + 1
    right = edge if side == "left" else min(red.shape[1], edge + reach + 1)
    top, bottom = max(0, round(point["y"]) - 9), min(red.shape[0], round(point["y"]) + 10)
    if evidence is not None:
        evidence.update({"schema": "box-lead-measurement-v1", "side": side,
                         "reference_point": [float(point["x"]), float(point["y"])],
                         "search_bounds": [left, top, right, bottom],
                         "selection_mode": "historical" if topology_safe else "nearest_band",
                         "candidate_point": None, "legacy_point": None,
                         "observation": "missing", "censoring": [],
                         "decision": "empty_search", "usable_observed_endpoint": False})
    if right <= left:
        return None
    rows = []
    for y in range(top, bottom):
        xs = np.flatnonzero(red[y, left:right]) + left
        groups = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        groups = [group for group in groups if len(group) >= 8 and
                  (edge - int(group[-1]) <= 2 if side == "left" else
                   int(group[0]) - edge <= 2)]
        if groups:
            group = max(groups, key=len)
            rows.append((y, len(group), int(group[0]), int(group[-1])))
    if not rows:
        if evidence is not None:
            evidence["decision"] = "no_body_connected_red_run"
        return None
    bands = []
    for row in rows:
        if not bands or row[0] > bands[-1][-1][0] + 1:
            bands.append([])
        bands[-1].append(row)
    ordered = sorted(bands, key=lambda band: abs(np.median([r[0] for r in band]) - point["y"]))
    if not topology_safe and len(ordered) > 1:
        distances = [abs(float(np.median([r[0] for r in band])) - point["y"])
                     for band in ordered[:2]]
        if distances[1] - distances[0] < 2:
            if evidence is not None:
                evidence.update(observation="ambiguous", decision="ambiguous_lead_bands")
            return None
    nearest = rows if topology_safe else ordered[0]
    strongest = max(row[1] for row in nearest)
    supported = [row for row in nearest if row[1] >= strongest - 2]
    y = float(np.median([row[0] for row in supported]))
    x = (min(row[2] for row in supported) - 1 if side == "left" else
         max(row[3] for row in supported) + 1)
    if evidence is not None:
        censoring = set()
        for row_y, _, first, last in supported:
            boundary = first == left if side == "left" else last == right - 1
            outside = left - 1 if side == "left" else right
            if boundary:
                if not 0 <= outside < red.shape[1]:
                    censoring.add("image_edge_along_lead")
                elif red[row_y, outside]:
                    censoring.add("lead_continues_outside_search")
            for neighbour, touches in ((top - 1, row_y == top), (bottom, row_y == bottom - 1)):
                if not touches:
                    continue
                if not 0 <= neighbour < red.shape[0]:
                    censoring.add("image_edge_across_lead")
                elif int(red[neighbour, first:last + 1].sum()) >= 8:
                    censoring.add("lead_band_continues_outside_search")
        selected_bands = sum(any(row in supported for row in band) for band in bands)
        observation = "ambiguous" if selected_bands > 1 else "censored" if censoring else "complete"
        evidence.update(candidate_point=[float(x), y], observation=observation,
                        censoring=sorted(censoring), selected_bands=selected_bands,
                        movement_delta=[float(x - point["x"]), float(y - point["y"])])
    if abs(x - point["x"]) > 15 or abs(y - point["y"]) > 10:
        if evidence is not None:
            evidence["decision"] = "movement_guard"
        return None
    if evidence is not None:
        evidence.update(legacy_point=[float(x), y], decision="legacy_accepted",
                        usable_observed_endpoint=evidence["observation"] == "complete")
    return float(x), y


def refine_box_pin_tips(perception, rgb, topology_safe=False):
    """Keep historical contacts for topology; broader precision runs after graph construction."""
    red = _red_mask(rgb)
    for designator, component in perception["components"].items():
        group = perception["pins"].get(designator, {})
        if component["type"] != "box" or not group:
            continue
        if topology_safe and (not designator.startswith("U") or
                              designator.startswith("USB") or not 4 <= len(group) <= 8):
            continue
        box = component["bbox"]
        candidates = {"left": [], "right": [], "top": [], "bottom": []}
        for pin in group.values():
            point = pin["point"]
            if topology_safe:
                side = "left" if point["x"] < box[0] else (
                    "right" if point["x"] > box[2] else None)
            else:
                side = ("left" if point["x"] < box[0] and box[1] <= point["y"] <= box[3] else
                    "right" if point["x"] > box[2] and box[1] <= point["y"] <= box[3] else
                    "top" if point["y"] < box[1] and box[0] <= point["x"] <= box[2] else
                    "bottom" if point["y"] > box[3] and box[0] <= point["x"] <= box[2] else None)
            if side is None:
                continue
            if side in {"left", "right"}:
                tip = _lead_tip(red, box, point, side, topology_safe=topology_safe)
            else:
                swapped = [box[1], box[0], box[3], box[2]]
                tip = _lead_tip(red.T, swapped, {"x": point["y"], "y": point["x"]},
                                "left" if side == "top" else "right")
                tip = (tip[1], tip[0]) if tip is not None else None
            if tip is not None:
                candidates[side].append((point, tip))
        for side, entries in candidates.items():
            axis = 0 if side in {"left", "right"} else 1
            median = float(np.median([tip[axis] for _, tip in entries])) if entries else 0.0
            counts = {}
            for _, tip in entries:
                key = (round(tip[0], 1), round(tip[1], 1))
                counts[key] = counts.get(key, 0) + 1
            for point, (x, y) in entries:
                if not topology_safe and counts[(round(x, 1), round(y, 1))] > 1:
                    continue
                if len(entries) >= 3 and abs((x, y)[axis] - median) > 8:
                    continue
                point["x"], point["y"] = x, y


def refine_output_pin_tips(output, rgb, y_origin):
    """Refine bottom-left output coordinates without rebuilding or merging nets."""
    perception = {"components": copy.deepcopy(output["components"]),
                  "pins": copy.deepcopy(output["pins"])}
    for component in perception["components"].values():
        x1, y1, x2, y2 = component["bbox"]
        component["bbox"] = [x1, y_origin - y2, x2, y_origin - y1]
    for group in perception["pins"].values():
        for pin in group.values():
            pin["point"]["y"] = y_origin - pin["point"]["y"]
    refine_box_pin_tips(perception, rgb)
    for cid, group in perception["pins"].items():
        for number, pin in group.items():
            output["pins"][cid][number]["point"] = {
                "x": pin["point"]["x"], "y": y_origin - pin["point"]["y"]}
