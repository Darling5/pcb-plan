"""Typed capacitor-value evidence; preserve actual OCR spelling and abstain on conflict."""
import math
import re

import numpy as np

from .oriented_pin_review import coloured_rereads, restore_box, rotate_box

DECIMAL = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
CAPACITANCE = re.compile(
    DECIMAL + r"(?:\s*-\s*" + DECIMAL + r")?\s*[pnum\u00b5\u03bc]?F"
    r"(?:\s*/\s*" + DECIMAL + r"\s*V)?", re.IGNORECASE)


def is_capacitance_value(text, allow_code=False):
    token = str(text).strip()
    return bool(CAPACITANCE.fullmatch(token) or allow_code and re.fullmatch(r"[1-9][0-9]{2}", token))


def read_capacitor_value_views(rgb, item, ocr, include_anchor=True, colour_reread=True):
    height, width = rgb.shape[:2]
    region = list(item["bbox"])
    anchor = (item.get("text_anchor") or {}).get("bbox")
    if include_anchor and anchor is not None:
        a, b, c, d = region
        e, f, g, h = anchor
        region = [min(a, e), min(b, f), max(c, g), max(d, h)]
    views = []
    for turn in (0, 1, 3):
        rotated = np.ascontiguousarray(np.rot90(rgb, turn))
        bounds = rotate_box(region, width, height, turn)
        texts = ocr.read_box_labels(rotated, bounds, padding=48)
        restored = [{**t, "bbox": restore_box(t["bbox"], width, height, turn)} for t in texts]
        if colour_reread:
            hints = [t for t in restored if not is_capacitance_value(t["text"]) and
                     re.search(r"[0-9].*[fF]", t["text"])]
            restored += coloured_rereads(ocr, rgb, hints[:8])
        views.append({"rotation": turn, "texts": restored})
    return views


def agreed_capacitor_value(views, anchor, *, max_distance=40):
    if (isinstance(max_distance, bool) or not isinstance(max_distance, (int, float)) or
            not math.isfinite(max_distance) or max_distance <= 0):
        raise ValueError('Capacitor value distance must be positive and finite')
    a, b, c, d = anchor
    origin = ((a + c) / 2, (b + d) / 2)
    candidates = []
    for view in views:
        for text in view["texts"]:
            x1, y1, x2, y2 = text["bbox"]
            centre = ((x1 + x2) / 2, (y1 + y2) / 2)
            if (text.get("score", 0) >= .9 and is_capacitance_value(text["text"]) and
                    math.dist(centre, origin) <= max_distance):
                candidates.append((view["rotation"], text["text"], centre))
    if not candidates or len({token for _, token, _ in candidates}) != 1:
        return None
    first = candidates[0][2]
    if (len({turn for turn, _, _ in candidates}) < 2 or
            any(math.dist(first, centre) > 5 for _, _, centre in candidates)):
        return None
    return candidates[0][1]


def recover_capacitor_values(detections, rgb, ocr, max_components=4, allow_code=False, anchor_scaled_distance=False, record_unconfirmed=False):
    if not isinstance(anchor_scaled_distance, bool):
        raise ValueError('Anchor-scaled capacitor value mode must be boolean')
    if not isinstance(record_unconfirmed, bool):
        raise ValueError('Unconfirmed capacitor view recording must be boolean')
    report = {"examined": 0, "values_added": 0, "warnings": []}
    for item in detections:
        literal=item.get('capacitor_parameter_evidence') or {}
        from .capacitor_parameter_binding import confirmed_measured_capacitor
        if ((item.get('primitive_evidence') or confirmed_measured_capacitor(item))
                and literal.get('literal')==item.get('value')
                and literal.get('kind') in ('typed_capacitance_span','joined_reference_span')):
            from .capacitor_parameter_binding import is_capacitance_literal
            if is_capacitance_literal(item.get('value')):
                continue
        if (item.get("type") != "c" or not item.get("visible_passive_pins") or
                is_capacitance_value(item.get("value"), allow_code=allow_code)):
            continue
        item["value"] = None
        anchor = (item.get("text_anchor") or {}).get("bbox")
        if (anchor is None or not callable(getattr(ocr, "read_box_labels", None)) or
                report["examined"] >= max_components):
            continue
        report["examined"] += 1
        try:
            views = read_capacitor_value_views(rgb, item, ocr)
            radius = max(40, min(80, 2*min(anchor[2]-anchor[0], anchor[3]-anchor[1]))) if anchor_scaled_distance else 40
            value = agreed_capacitor_value(views, anchor, max_distance=radius)
            if value is not None:
                item["value"] = value
                report["values_added"] += 1
            elif record_unconfirmed:
                report.setdefault('unconfirmed', []).append(dict(component=item['designator'],
                                                                views=views, radius=radius))
        except Exception as exc:
            report["warnings"].append({"type": "capacitor_value_review_failed",
                                       "designator": item.get("designator"),
                                       "error_type": type(exc).__name__})
    return report
