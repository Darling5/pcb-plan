"""Split reported wires at visible same-net capacitor or power-symbol branches."""
from __future__ import annotations

import math
import re

import numpy as np

from .segment import ink_mask


REF = re.compile(r"([^,()\s]+)\.([^,()\s]+)")


def contact_colour_supported(red, green, point, other, y_origin):
    dx, dy = other["x"] - point["x"], -(other["y"] - point["y"])
    length = math.hypot(dx, dy)
    if length < 5:
        return False
    dx, dy = dx / length, dy / length
    inner, outer = [], []
    for offset in range(3, 9):
        hits = []
        for sign, mask in ((-1, red), (1, green)):
            x = round(point["x"] + sign * dx * offset)
            y = round(y_origin - point["y"] + sign * dy * offset)
            if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
                hits.append(False)
                continue
            region = mask[max(0, y - 1):min(mask.shape[0], y + 2),
                          max(0, x - 1):min(mask.shape[1], x + 2)]
            hits.append(bool(region.size and region.any()))
        inner.append(hits[0])
        outer.append(hits[1])
    return sum(inner) >= 4 and sum(outer) >= 4


def refine_wire_endpoints(output, rgb, y_origin, ink_threshold=60.0, component_types=None,
                          require_contact_colour=False, preserve_existing_contacts=False,
                          axis_tolerance=1.0, trim_box_leads=False):
    """Align free wire ends to same-net visible pin contacts, preserving junctions."""
    if (not 1 <= axis_tolerance <= 3 or
            (axis_tolerance > 1 and not require_contact_colour)):
        raise ValueError("Axis tolerance must be 1..3; values above 1 require colour evidence")
    ink = ink_mask(rgb, ink_threshold)
    changed = 0
    allowed = {"box", "gnd", "v", "net_input", "net_output", "net_short",
               "net_bidirection", "pin", "testpoint"}
    if component_types is not None:
        allowed = set(component_types)
    if trim_box_leads and (allowed != {"box"} or not require_contact_colour or
                           not preserve_existing_contacts):
        raise ValueError("Box-lead trimming requires box-only colour and existing-contact guards")
    if require_contact_colour:
        from .power import _red_mask
        red = _red_mask(rgb)
        pixels = np.asarray(rgb).astype(np.int16)
        green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
                 (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    for net in output["nets"].values():
        pins = []
        existing_contacts = []
        for cid, number in REF.findall(net.get("hyperGraph", "")):
            pin = output["pins"].get(cid, {}).get("pin_" + number)
            if pin:
                existing_contacts.append(pin["point"])
                if output["components"].get(cid, {}).get("type") in allowed:
                    pins.append((pin["point"], output["components"][cid]))
        usage = {}
        for edge in net["edges"].values():
            for p in edge:
                key = (round(p["x"], 1), round(p["y"], 1))
                usage[key] = usage.get(key, 0) + 1
        for edge in net["edges"].values():
            a, b = edge
            horizontal = abs(a["y"] - b["y"]) <= axis_tolerance
            vertical = abs(a["x"] - b["x"]) <= axis_tolerance
            if horizontal == vertical:
                continue
            for end, other in ((a, b), (b, a)):
                if usage.get((round(end["x"], 1), round(end["y"], 1)), 0) != 1:
                    continue
                if preserve_existing_contacts and any(
                        math.hypot(pin["x"] - end["x"], pin["y"] - end["y"]) <= 2
                        for pin in existing_contacts):
                    continue
                candidates = []
                for pin, component in pins:
                    distance = math.hypot(pin["x"] - end["x"], pin["y"] - end["y"])
                    across = abs(pin["y"] - end["y"]) if horizontal else abs(pin["x"] - end["x"])
                    axis = "x" if horizontal else "y"
                    if not .5 < distance <= (60 if trim_box_leads else 22) or across > 2:
                        continue
                    if ((pin[axis] - other[axis]) * (end[axis] - other[axis]) <= 0 or
                            abs(pin[axis] - other[axis]) < 5):
                        continue
                    if trim_box_leads and not _trim_box_lead_supported(
                            ink, red, pin, end, component["bbox"], y_origin):
                        continue
                    if trim_box_leads and math.hypot(pin["x"] - other["x"], pin["y"] - other["y"]) >= math.hypot(
                            end["x"] - other["x"], end["y"] - other["y"]):
                        continue
                    steps = max(2, math.ceil(distance) + 1)
                    hits = []
                    for x, y in zip(np.linspace(end["x"], pin["x"], steps),
                                    np.linspace(y_origin - end["y"], y_origin - pin["y"], steps)):
                        xx, yy = round(x), round(y)
                        patch = ink[max(0, yy - 1):min(ink.shape[0], yy + 2),
                                    max(0, xx - 1):min(ink.shape[1], xx + 2)]
                        hits.append(bool(patch.size and patch.any()))
                    if sum(hits) >= .9 * len(hits):
                        candidates.append((distance, pin))
                candidates.sort(key=lambda item: item[0])
                if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 2):
                    continue
                pin = candidates[0][1]
                if require_contact_colour and not contact_colour_supported(red, green, pin, other, y_origin):
                    continue
                end["x"], end["y"] = float(pin["x"]), float(pin["y"])
                changed += 1
    return changed


def _trim_box_lead_supported(ink, red, point, endpoint, box, y_origin):
    from .direct_contact_review import body_end, red_lead_to_body
    import cv2

    pin = (point["x"], y_origin - point["y"])
    old = (endpoint["x"], y_origin - endpoint["y"])
    a, b, c, d = box
    image_box = (a, y_origin - d, c, y_origin - b)
    body = body_end(pin, image_box)
    if body is None or not red_lead_to_body(red, pin, image_box):
        return False
    dx, dy = pin[0] - body[0], pin[1] - body[1]
    length2 = dx * dx + dy * dy
    t = ((old[0] - body[0]) * dx + (old[1] - body[1]) * dy) / length2
    if not 0 < t < 1 or math.dist(old, (body[0] + t * dx, body[1] + t * dy)) > 1:
        return False
    left = math.floor(min(body[0], pin[0])) - 2
    top = math.floor(min(body[1], pin[1])) - 2
    right = math.ceil(max(body[0], pin[0])) + 3
    bottom = math.ceil(max(body[1], pin[1])) + 3
    if left < 0 or top < 0 or right > ink.shape[1] or bottom > ink.shape[0]:
        return False
    nodes = [(round(x - left), round(y - top)) for x, y in (body, old, pin)]
    corridor = np.zeros((bottom - top, right - left), dtype=np.uint8)
    cv2.line(corridor, nodes[0], nodes[2], 1, thickness=3)
    _, labels = cv2.connectedComponents(
        (ink[top:bottom, left:right] & (corridor > 0)).astype(np.uint8), connectivity=8)
    shared = None
    for x, y in nodes:
        found = set(np.unique(labels[y - 1:y + 2, x - 1:x + 2])) - {0}
        shared = found if shared is None else shared & found
    return len(shared) == 1


def _has_branch(ink, x, y, horizontal):
    height, width = ink.shape
    x, y = round(x), round(y)
    for sign in (-1, 1):
        streak = 0
        for offset in range(3, 17):
            xx = x if horizontal else x + sign * offset
            yy = y + sign * offset if horizontal else y
            if not (1 <= xx < width - 1 and 1 <= yy < height - 1):
                break
            present = (ink[yy, xx - 1:xx + 2].any() if horizontal else
                       ink[yy - 1:yy + 2, xx].any())
            if not present:
                break
            streak += 1
        if streak >= 8:
            return True
    return False


def _box_branch_supported(ink, red, green, point, box, y_origin, horizontal):
    from .direct_contact_review import body_end, red_lead_to_body
    import cv2

    x, y = point["x"], y_origin - point["y"]
    a, b, c, d = box
    image_box = (a, y_origin - d, c, y_origin - b)
    end = body_end((x, y), image_box)
    if end is None:
        return False
    # A branch lead must approach across the rail, not run along it.
    if (horizontal and abs(end[0] - x) > 1) or (not horizontal and abs(end[1] - y) > 1):
        return False
    if not red_lead_to_body(red, (x, y), image_box):
        return False
    rail = [(x + sign * 10, y) if horizontal else (x, y + sign * 10)
            for sign in (-1, 1)]
    nodes = [end, (x, y), *rail]
    left = math.floor(min(p[0] for p in nodes)) - 2
    top = math.floor(min(p[1] for p in nodes)) - 2
    right = math.ceil(max(p[0] for p in nodes)) + 3
    bottom = math.ceil(max(p[1] for p in nodes)) + 3
    if left < 0 or top < 0 or right > red.shape[1] or bottom > red.shape[0]:
        return False
    local = [(round(xx - left), round(yy - top)) for xx, yy in nodes]
    corridor = np.zeros((bottom - top, right - left), dtype=np.uint8)
    for index in (0, 2, 3):
        cv2.line(corridor, local[1], local[index], 1, thickness=3)
    # Mixed red/green antialias pixels may be brown; test raw ink connectivity
    # after independently verifying the red lead and both green rail ends.
    _, labels = cv2.connectedComponents(
        (ink[top:bottom, left:right] & (corridor > 0)).astype(np.uint8),
        connectivity=8)
    shared = None
    for index, (xx, yy) in enumerate(local):
        if index in (2, 3):
            gx, gy = round(nodes[index][0]), round(nodes[index][1])
            if not green[gy - 1:gy + 2, gx - 1:gx + 2].any():
                return False
        found = set(np.unique(labels[yy - 1:yy + 2, xx - 1:xx + 2])) - {0}
        shared = found if shared is None else shared & found
    return len(shared) == 1


def split_visible_symbol_branches(output, rgb, y_origin, ink_threshold=60.0,
                                  component_types=None):
    """Split only same-net edges; this never changes pin membership or net count."""
    ink = ink_mask(rgb, ink_threshold)
    allowed = {"c", "gnd", "v", "vcc", "vdd"} if component_types is None else set(component_types)
    if "box" in allowed:
        from .power import _red_mask
        red = _red_mask(rgb)
        pixels = np.asarray(rgb).astype(np.int16)
        green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
                 (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    changed = 0
    for net in output["nets"].values():
        points = []
        for designator, number in REF.findall(net.get("hyperGraph", "")):
            component = output["components"].get(designator, {})
            if component.get("type") not in allowed:
                continue
            pin = output["pins"].get(designator, {}).get("pin_" + number)
            if pin:
                points.append((pin["point"], component))
        if not points:
            continue
        edges = {}
        for edge in net["edges"].values():
            first, last = edge
            dx, dy = last["x"] - first["x"], last["y"] - first["y"]
            length2 = dx * dx + dy * dy
            if length2 < 400 or not (abs(dx) <= 1 or abs(dy) <= 1):
                edges[f"edge_{len(edges) + 1}"] = edge
                continue
            cuts = {}
            for point, component in points:
                x, y = point["x"], point["y"]
                t = ((x - first["x"]) * dx + (y - first["y"]) * dy) / length2
                if not 0 < t < 1 or min(t, 1 - t) * math.sqrt(length2) < 10:
                    continue
                nx, ny = first["x"] + t * dx, first["y"] + t * dy
                if component.get("type") == "box" and not _box_branch_supported(
                        ink, red, green, point, component["bbox"], y_origin, abs(dy) <= 1):
                    continue
                if (math.hypot(x - nx, y - ny) <= 1 and
                        _has_branch(ink, nx, y_origin - ny, abs(dy) <= 1)):
                    cuts[round(t, 5)] = t
            if not cuts:
                edges[f"edge_{len(edges) + 1}"] = edge
                continue
            parameters = [0.0, *(cuts[key] for key in sorted(cuts)), 1.0]
            for start, end in zip(parameters, parameters[1:]):
                edges[f"edge_{len(edges) + 1}"] = [
                    {"x": first["x"] + start * dx, "y": first["y"] + start * dy},
                    {"x": first["x"] + end * dx, "y": first["y"] + end * dy},
                ]
            changed += len(cuts)
        net["edges"] = edges
    return changed
