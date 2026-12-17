"""Bounded shape-first voltage proposals; never infer a label from a neighbour."""
import math

import cv2
import numpy as np

from .oriented_pin_review import rotate_box, restore_box
from .power import (classify_power_label, normalize_power_label, voltage_body_candidates,
                    fit_voltage_symbol_body, voltage_body_contact)
from .topology import project


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _transform_bounds(box, width, height, rotation, *, restore=False):
    transform = restore_box if restore else rotate_box
    a, b, c, d = box
    result = transform([a, b, c - 1, d - 1], width, height, rotation)
    return [result[0], result[1], result[2] + 1, result[3] + 1]


def read_voltage_views(rgb, body, ocr):
    """Exactly two views of one geometry-defined crop, not a rotation sweep."""
    reader = getattr(ocr, "read_box_labels", None)
    if reader is None:
        return {"views": [], "agreed_label": None, "reason": "missing_crop_reader"}
    height, width = rgb.shape[:2]
    rotation = body["rotation"]
    view = np.rot90(rgb, rotation)
    a, b, c, d = _transform_bounds(body["bbox"], width, height, rotation)
    span = max(c - a, d - b)
    bounds = [max(0, math.floor(a - 2 * span)), max(0, math.floor(b - 2 * span)),
              min(view.shape[1], math.ceil(c + 2 * span)),
              min(view.shape[0], math.ceil(d + span))]
    left, top, right, bottom = bounds
    crop = np.ascontiguousarray(view[top:bottom, left:right])
    gray = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    records, labels = [], []
    for name, patch in (("colour", crop), ("gray", gray)):
        texts, legal = [], []
        for text in reader(patch, [0, 0, patch.shape[1], patch.shape[0]], padding=0):
            box = [text["bbox"][0] + left, text["bbox"][1] + top,
                   text["bbox"][2] + left, text["bbox"][3] + top]
            above_bar = (top <= box[1] < box[3] <= b + 1 and
                         left <= box[0] < box[2] <= right and
                         a - span <= (box[0] + box[2]) / 2 <= c + span)
            valid = (above_bar and float(text.get("score", 0)) >= .9 and
                     classify_power_label(text["text"]) == "v")
            if valid:
                legal.append(normalize_power_label(text["text"]))
            texts.append({**text, "bbox": _transform_bounds(box, width, height, rotation, restore=True),
                          "normalized_view_bbox": box, "eligible": valid})
        labels.append(legal)
        records.append({"view": name, "texts": texts, "eligible_labels": sorted(legal)})
    agreed = labels[0][0] if len(labels[0]) == 1 and labels[0] == labels[1] else None
    return {"views": records, "agreed_label": agreed, "rotation": rotation,
            "normalized_crop_bbox": bounds,
            "boundary": "Two preprocessing views share one model and crop; agreement is not independent truth."}


def propose_missing_voltages(output, rgb, y_origin, ocr, *, max_candidates=4):
    """Return evidence only; no component/net insertion or graph modification."""
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or not 0 <= max_candidates <= 4:
        raise ValueError("Voltage recovery budget must be an integer from zero to four")
    boxes = {cid: [c["bbox"][0], y_origin - c["bbox"][3],
                   c["bbox"][2], y_origin - c["bbox"][1]]
             for cid, c in output["components"].items()}
    blocked = [box for cid, box in boxes.items() if output["components"][cid]["type"] not in {"v", "gnd"}]
    powers = [box for cid, box in boxes.items() if output["components"][cid]["type"] in {"v", "gnd"}]
    bodies = voltage_body_candidates(rgb)
    candidates = [body for body in bodies
                  if not any(_overlaps(body["bbox"], box) for box in powers) and
                  fit_voltage_symbol_body(rgb, body["bbox"], blocked_boxes=blocked, candidates=bodies) is not None]
    wires = {nid: [[(p["x"], y_origin - p["y"]) for p in edge] for edge in net["edges"].values()]
             for nid, net in output["nets"].items()}
    points = [(pin["point"]["x"], y_origin - pin["point"]["y"])
              for group in output["pins"].values() for pin in group.values()]
    records = []
    for body in candidates[:max_candidates]:
        contact = voltage_body_contact(rgb, body, [s for group in wires.values() for s in group])
        targets = [nid for nid, group in wires.items() if contact is not None and
                   any(project(contact["point"], segment)[0] <= 2 for segment in group)]
        if contact is None or len(targets) != 1 or any(math.dist(contact["point"], p) <= 2 for p in points):
            records.append({"body": body, "accepted": False, "reason": "unproven_unique_contact",
                            "contact": contact, "target_nets": targets})
            continue
        review = read_voltage_views(rgb, body, ocr)
        records.append({"body": body, "contact": contact, "target_nets": targets,
                        "accepted": review["agreed_label"] is not None, **review})
    return {"records": records, "raw_shape_candidates": len(bodies),
            "unclaimed_guarded_candidates": len(candidates),
            "budget_omitted": max(0, len(candidates) - max_candidates),
            "max_ocr_calls": 2 * max_candidates,
            "actual_ocr_views": sum(len(r.get("views", [])) for r in records),
            "prediction_changed": False}
