"""Resolve a displaced designator from captions between aligned device bodies."""

import re
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph

REFERENCE = re.compile(r"(?:IC|U)[1-9][0-9]*")


def _caption(rgb, box, boxes, recognize):
    left, top, right, _ = box
    previous = [bottom for a, _, c, bottom in boxes
                if 10 <= top-bottom <= 90 and abs(a-left) <= 5 and abs(c-right) <= 5]
    if len(previous) != 1:
        return None
    patch = rgb[previous[0]+2:top-2, max(0, left-6):right+6]
    r, g, b = np.moveaxis(patch.astype(np.int16), 2, 0)
    teal = (g > r+25) & (b > r+25) & (abs(g-b) < 35)
    rows = np.flatnonzero(teal.any(axis=1))
    bands = [span for span in np.split(rows, np.flatnonzero(np.diff(rows)>1)+1)
             if 5 <= len(span) <= 24]
    if len(bands) != 2:
        return None
    views = []
    for band in bands:
        y1, y2 = band[0], band[-1]+1
        columns = np.flatnonzero(teal[y1:y2].any(axis=0))
        x1, x2 = columns[0], columns[-1]+1
        view = patch[y1:y2, x1:x2].copy()
        view[~teal[y1:y2, x1:x2]] = 255
        padded = cv2.copyMakeBorder(view, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255,255,255))
        views.extend(cv2.resize(padded, None, fx=scale, fy=scale, interpolation=mode)
                     for scale, mode in ((4, cv2.INTER_CUBIC), (5, cv2.INTER_LINEAR)))
    reads = recognize(views)
    if len(reads) != 4 or any(row.get("score", 0) < .90 for row in reads):
        return None
    ref, second_ref, model, second_model = (row.get("text") for row in reads)
    if ref and REFERENCE.fullmatch(ref) and ref == second_ref and model and model == second_model:
        return ref, model
    return None


def recover_adjacent_body_references(document, rgb, box_origin, recognize):
    """Rekey one verified pair without changing any measured geometry."""
    components = document["components"]
    pins = document["pins"]
    pending = [ref for ref, item in components.items()
               if ref.startswith("UNRESOLVED_BODY_") and item["type"] == "box" and not pins.get(ref)]
    if not 1 <= len(pending) <= 16:
        return {}
    boxes = {}
    for ref, item in components.items():
        if item["type"] == "box":
            a, b, c, d = map(round, item["bbox"])
            boxes[ref] = (a, box_origin-d, c, box_origin-b)
    plans = []
    for ref in pending:
        observed = _caption(rgb, boxes[ref], boxes.values(), recognize)
        if not observed:
            continue
        occupied, model = observed
        if occupied not in boxes or not pins.get(occupied) or components[ref].get("name") != model:
            continue
        a, b, c, d = boxes[ref]
        x, y, z, w = boxes[occupied]
        if max(abs(a-x), abs(c-z), abs((d-b)-(w-y))) > 5 or abs(b-y) > 200:
            continue
        other = _caption(rgb, boxes[occupied], boxes.values(), recognize)
        if not other:
            continue
        free, other_model = other
        if free not in components and other_model == model:
            plans.append((ref, occupied, free, model))
    claims = Counter(key for ref, occupied, free, _ in plans for key in (ref, occupied, free))
    moves, models = {}, {}
    for ref, occupied, free, model in plans:
        if all(claims[key] == 1 for key in (ref, occupied, free)):
            moves.update({ref: occupied, occupied: free})
            models.update({ref: model, occupied: model})
    if not moves:
        return {}
    for net in document["nets"].values():
        members = parse_hypergraph(net["hyperGraph"], components)
        parts = [member.rpartition(".") for member in members]
        if any(ref in moves for ref, _, _ in parts):
            net["hyperGraph"] = "(" + ",".join(moves.get(ref, ref)+dot+number
                                               for ref, dot, number in parts) + ")"
    document["components"] = {
        moves.get(ref, ref): dict(item, name=models[ref], Name=models[ref]) if ref in moves else item
        for ref, item in components.items()
    }
    document["pins"] = {moves.get(ref, ref): item for ref, item in pins.items()}
    return moves
