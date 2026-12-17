"""Align existing IC pins across a visible red lead, never infer its endpoint."""
import math

import numpy as np

from .direct_contact_review import connected_red_contact
from .edarace_bridge import parse_hypergraph, split_ref


def _axis_tip(red, green, box, point, side):
    edge = round(box[0] if side == "left" else box[2])
    direction = -1 if side == "left" else 1
    distance = direction * (point[0] - edge)
    if not 10 <= distance <= 60:
        return None
    xs = edge + direction * np.arange(2, max(10, math.floor(distance) - 3))
    if xs.min() < 0 or xs.max() >= red.shape[1]:
        return None
    bands = []
    for y in range(max(0, round(point[1]) - 12), min(red.shape[0], round(point[1]) + 13)):
        if not red[y, xs].all():
            continue
        if not bands or y > bands[-1][-1] + 1:
            bands.append([])
        bands[-1].append(y)
    if not bands:
        return None
    bands.sort(key=lambda band: abs(float(np.median(band)) - point[1]))
    axis = float(np.median(bands[0]))
    if len(bands[0]) > 4 or not .5 < abs(axis - point[1]) <= 10:
        return None
    if len(bands) > 1 and abs(float(np.median(bands[1])) - point[1]) - abs(axis - point[1]) < 2:
        return None
    x, y = round(point[0]), round(axis)
    if not 6 <= x < red.shape[1] - 6 or not 6 <= y < red.shape[0] - 6:
        return None
    if not red[y - 1:y + 2, x - 1:x + 2].any():
        return None
    # Green wires and NC crosses are handled by their dedicated contact passes.
    if green[y - 6:y + 7, x - 6:x + 7].any():
        return None
    return point[0], axis


def refine_red_lead_axes(output, rgb, y_origin):
    pixels = np.asarray(rgb).astype(np.int16)
    red = ((pixels[:, :, 0] > pixels[:, :, 1] + 25) &
           (pixels[:, :, 0] > pixels[:, :, 2] + 20) & (pixels[:, :, 0] > 60))
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 20) & (pixels[:, :, 1] > 60))
    original = {(cid, key): (pin["point"]["x"], y_origin - pin["point"]["y"])
                for cid, group in output["pins"].items() for key, pin in group.items()}
    owners = {}
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net.get("hyperGraph"), output["components"]):
            resolved = split_ref(ref, output["components"])
            if resolved:
                cid, number = resolved
                owners.setdefault((cid, "pin_" + number), set()).add(nid)
    proposals = []
    for identity, point in original.items():
        cid, key = identity
        component = output["components"].get(cid, {})
        if component.get("type") != "box":
            continue
        a, b, c, d = component["bbox"]
        box = [a, y_origin - d, c, y_origin - b]
        x, y = point
        side = ("left" if x < a and box[1] <= y <= box[3] else
                "right" if x > c and box[1] <= y <= box[3] else
                "top" if y < box[1] and a <= x <= c else
                "bottom" if y > box[3] and a <= x <= c else None)
        if side in {"left", "right"}:
            tip = _axis_tip(red, green, box, point, side)
        elif side is not None:
            tip = _axis_tip(red.T, green.T, [box[1], a, box[3], c], (y, x),
                            "left" if side == "top" else "right")
            tip = (tip[1], tip[0]) if tip is not None else None
        else:
            tip = None
        if tip is not None and connected_red_contact(red, tip, box, tip, box):
            proposals.append((identity, tip))

    def safe_neighbour(identity, tip, other):
        if identity[0] == other[0]:
            return False
        if len(owners.get(identity, set())) == 1 and owners.get(identity) == owners.get(other):
            return True
        # Distinct symbols may intentionally share a contact. Require the raw
        # red path through both bodies, not merely nearby reported coordinates.
        first, second = (output["components"][key[0]] for key in (identity, other))
        if second.get("type") not in {"box", "gnd", "v"} or "bbox" not in second:
            return False
        def image_box(component):
            a, b, c, d = component["bbox"]
            return a, y_origin - d, c, y_origin - b
        return connected_red_contact(red, tip, image_box(first), original[other], image_box(second))

    changes = []
    for identity, tip in proposals:
        if any(identity != other and math.dist(tip, other_tip) <= 5 for other, other_tip in proposals):
            continue
        if any(identity != other and math.dist(tip, old) <= 5 and
               not safe_neighbour(identity, tip, other) for other, old in original.items()):
            continue
        cid, key = identity
        pin = output["pins"][cid][key]
        target = {"x": float(tip[0]), "y": float(y_origin - tip[1])}
        changes.append({"component": cid, "pin": key, "before": dict(pin["point"]), "after": target})
        pin["point"] = target
    return {"pins_moved": len(changes), "changes": changes}
