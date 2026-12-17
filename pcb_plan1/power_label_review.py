"""Bounded consensus for weak numeric voltage labels; no spelling repair."""
from collections import Counter
import math
import re

import cv2


VOLTAGE = re.compile(r"[+-]?\d+(?:[.,]\d+)?V")


def suppress_weak_duplicate_candidates(candidates):
    """One text footprint cannot own both a strong and weak power detection."""
    def score(item):
        value = (item.get("text_anchor") or {}).get("score", 0)
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    def same_footprint(first, second):
        a = (first.get("text_anchor") or {}).get("bbox")
        b = (second.get("text_anchor") or {}).get("bbox")
        if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != 4 or len(b) != 4:
            return False
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in [*a, *b]):
            return False
        if a[0] >= a[2] or a[1] >= a[3] or b[0] >= b[2] or b[1] >= b[3]:
            return False
        centres = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for box in (a, b)]
        return max(abs(x - y) for x, y in zip(a, b)) <= 2 and math.dist(*centres) <= 2

    removed = {}
    for index, item in enumerate(candidates):
        confidence = score(item)
        if item.get("type") not in {"v", "gnd"} or confidence is None or not 0 <= confidence < .9:
            continue
        owners = [i for i, other in enumerate(candidates) if i != index and
                  other.get("type") == item["type"] and score(other) is not None and
                  .9 <= score(other) <= 1 and same_footprint(item, other)]
        if len(owners) == 1:
            removed[index] = owners[0]
    kept = [item for i, item in enumerate(candidates) if i not in removed]
    report = {"removed": [{"index": i, "kept_index": owner,
                           "discarded_anchor": candidates[i]["text_anchor"],
                           "kept_anchor": candidates[owner]["text_anchor"]}
                          for i, owner in removed.items()]}
    return kept, report


def label_views(rgb, box):
    a, b, c, d = box
    left, top = max(0, math.floor(a) - 2), max(0, math.floor(b) - 2)
    right, bottom = min(rgb.shape[1], math.ceil(c) + 2), min(rgb.shape[0], math.ceil(d) + 2)
    if right <= left or bottom <= top or max(right - left, bottom - top) > 256:
        return []
    patch = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    mono = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return [cv2.resize(view, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            for view in (patch, cv2.cvtColor(mono, cv2.COLOR_GRAY2RGB))]


def agreed_numeric_replacement(anchor, readings):
    score = anchor.get("score", 1)
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score) or not 0 <= score < .9:
        return None
    if len(readings) != 2:
        return None
    values = [r.get("text") for r in readings]
    if values[0] != values[1] or values[0] == anchor.get("text"):
        return None
    if not isinstance(values[0], str) or not VOLTAGE.fullmatch(values[0]):
        return None
    if any(not isinstance(r.get("score"), (int, float)) or isinstance(r["score"], bool) or
           not math.isfinite(r["score"]) or not .9 <= r["score"] <= 1 for r in readings):
        return None
    return values[0]


def review_power_labels(detections, rgb, reader, *, max_labels=16):
    report = {"updates": [], "warnings": [], "views": 0}
    if not callable(reader):
        report["warnings"].append({"type": "power_label_reader_unavailable"})
        return report
    counts = Counter(d["designator"] for d in detections)
    plans, views = [], []
    anchors = [(d, d["text_anchor"]) for d in detections if d.get("text_anchor")]
    for item, anchor in anchors:
        text, score = anchor.get("text"), anchor.get("score", 1)
        if (item["type"] != "v" or counts[item["designator"]] != 1 or item.get("value") != text or
                not isinstance(text, str) or not VOLTAGE.fullmatch(text) or
                not isinstance(score, (int, float)) or isinstance(score, bool) or
                not math.isfinite(score) or not 0 <= score < .9):
            continue
        a, b, c, d = anchor["bbox"]
        if any(other is not item and min(c, other_anchor["bbox"][2]) > max(a, other_anchor["bbox"][0]) and
               min(d, other_anchor["bbox"][3]) > max(b, other_anchor["bbox"][1])
               for other, other_anchor in anchors):
            continue
        crops = label_views(rgb, anchor["bbox"])
        if len(crops) != 2:
            continue
        plans.append(item)
        views.extend(crops)
    if len(plans) > max_labels:
        report["warnings"].append({"type": "power_label_view_budget_exceeded"})
        return report
    if not views:
        return report
    report["views"] = len(views)
    try:
        readings = reader(views)
        if not isinstance(readings, list) or len(readings) != len(views):
            raise ValueError("Power label recognition length mismatch")
        for reading in readings:
            score = reading.get("score") if isinstance(reading, dict) else None
            if (not isinstance(reading, dict) or not isinstance(reading.get("text"), str) or
                    not isinstance(score, (int, float)) or isinstance(score, bool) or
                    not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError("Malformed power label reading")
    except Exception as error:
        report["warnings"].append({"type": "power_label_reader_failed", "detail": str(error)})
        return report
    for i, item in enumerate(plans):
        pair = readings[2 * i:2 * i + 2]
        value = agreed_numeric_replacement(item["text_anchor"], pair)
        if value is not None:
            report["updates"].append({"component": item["designator"], "before": item["value"],
                                      "after": value, "readings": pair})
            item["value"] = value
    return report
