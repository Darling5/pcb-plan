"""Bounded views for missing values beside vertically printed resistor labels."""
import math
from collections import Counter

import cv2
import numpy as np

from .segment import is_resistance_value, ink_mask, background_colour
from .power import _red_mask


def value_views(rgb, detection):
    anchor = detection.get("text_anchor") or {}
    if (detection.get("type") != "r" or
            detection.get("value") not in (None, "") or
            float(anchor.get("score", 0)) < .9):
        return None
    a, b, c, d = anchor["bbox"]
    if d - b < 1.3 * (c - a) or min(c - a, d - b) <= 0:
        return None
    x1, y1, x2, y2 = detection["bbox"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if not (c <= cx or a >= cx):
        return None
    height, width = rgb.shape[:2]
    # Mirror the label column across the body; preserve its observed text scale.
    left, right = math.floor(2 * cx - c - 2), math.ceil(2 * cx - a + 2)
    top, bottom = math.floor(b - .3 * (d - b)), math.ceil(d + .3 * (d - b))
    if left < 0 or top < 0 or right > width or bottom > height:
        return None
    crop = rgb[top:bottom, left:right]
    pixels = crop.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    ink = ink_mask(crop).astype(bool) & ~_red_mask(crop) & ~green
    if ink.sum() < 8 or any((ink[0].any(), ink[-1].any(), ink[:, 0].any(), ink[:, -1].any())):
        return None
    colour = np.full_like(crop, 255)
    colour[ink] = crop[ink]
    mono = np.full_like(crop, 255)
    mono[ink] = 0
    views = []
    for turn in (1, 3):
        for image in (colour, mono):
            image = np.rot90(image, turn).copy()
            views.append(cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    return {"bounds": [left, top, right, bottom], "views": views}


def agreed_value(readings):
    if len(readings) != 4:
        return None
    values = set()
    for start in (0, 2):
        pair = readings[start:start + 2]
        words = [str(r["text"]).strip() for r in pair]
        if (words[0] == words[1] and is_resistance_value(words[0]) and
                all(float(r["score"]) >= .9 for r in pair)):
            values.add(words[0])
    return next(iter(values)) if len(values) == 1 else None


def recover_values(detections, rgb, texts, reader):
    """Only fill empty fields after image ownership and one atomic OCR batch."""
    from .resistor_contact_geometry import rectangular_resistor_contacts

    report = {"updates": [], "rejected": [], "warnings": [], "regions": 0, "ocr_views": 0}
    if not callable(reader):
        report["warnings"].append({"type": "oriented_resistor_reader_unavailable"})
        return report
    counts = Counter(d.get("designator") for d in detections)
    background = background_colour(rgb)

    def overlaps(first, last):
        return min(first[2], last[2]) > max(first[0], last[0]) and min(first[3], last[3]) > max(first[1], last[1])

    def occupied(bounds, text):
        box = text["bbox"]
        if not overlaps(bounds, box):
            return False
        a, b = max(bounds[0], math.floor(box[0])), max(bounds[1], math.floor(box[1]))
        c, d = min(bounds[2], math.ceil(box[2])), min(bounds[3], math.ceil(box[3]))
        patch = rgb[b:d, a:c]
        if not patch.size:
            return False
        p = patch.astype(np.int16)
        green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
        return bool((ink_mask(patch, background=background).astype(bool) &
                     ~_red_mask(patch) & ~green).any())

    candidates = []
    for item in detections:
        cid, anchor = item.get("designator"), item.get("text_anchor") or {}
        if not cid or counts[cid] != 1 or anchor.get("text", "").strip().upper() != cid.upper():
            continue
        crop = value_views(rgb, item)
        if crop is None:
            continue
        a, b, c, d = item["bbox"]
        centre, radius = [(a + c) / 2, (b + d) / 2], 2 * max(c - a, d - b)
        model = rectangular_resistor_contacts(rgb, centre,
            [centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius])
        reason = None
        if model is None:
            reason = "unproven_resistor_body"
        elif any(other is not item and overlaps(model["body_bbox"], other["bbox"]) for other in detections):
            reason = "body_has_other_owner"
        elif any(other is not item and overlaps(crop["bounds"], other["bbox"]) for other in detections):
            reason = "crop_overlaps_other_body"
        elif any(occupied(crop["bounds"], text) for text in texts
                 if not (text.get("text", "").strip().upper() == cid.upper() and text["bbox"] == anchor["bbox"])):
            reason = "crop_has_existing_text_owner"
        if reason:
            report["rejected"].append({"component": cid, "reason": reason})
        else:
            candidates.append((item, crop))
    unique = []
    for i, (item, crop) in enumerate(candidates):
        if any(i != j and overlaps(crop["bounds"], other["bounds"]) for j, (_, other) in enumerate(candidates)):
            report["rejected"].append({"component": item["designator"], "reason": "shared_value_region"})
        else:
            unique.append((item, crop))
    if len(unique) > 16:
        report["warnings"].append({"type": "oriented_resistor_batch_budget_exceeded",
                                   "eligible_regions": len(unique)})
        return report
    report["regions"] = len(unique)
    views = [view for _, crop in unique for view in crop["views"]]
    if not views:
        return report
    report["ocr_views"] = len(views)
    try:
        readings = reader(views)
        if len(readings) != len(views) or any(not isinstance(r.get("text"), str) or
                not math.isfinite(float(r["score"])) or not 0 <= float(r["score"]) <= 1 for r in readings):
            raise ValueError("Invalid oriented resistor recognition batch")
        values = [agreed_value(readings[i * 4:i * 4 + 4]) for i in range(len(unique))]
    except Exception as error:
        report["warnings"].append({"type": "oriented_resistor_recognition_failed", "error": str(error)})
        return report
    for i, ((item, crop), value) in enumerate(zip(unique, values)):
        record = {"component": item["designator"], "bounds": crop["bounds"],
                  "readings": readings[i * 4:i * 4 + 4], "value": value}
        if value is None:
            report["rejected"].append({**record, "reason": "no_unique_literal_agreement"})
        else:
            item["value"] = value
            report["updates"].append(record)
    return report
