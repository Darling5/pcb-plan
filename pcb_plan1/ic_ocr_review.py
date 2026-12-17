"""Bounded image-view consensus helpers; no part-name or pin-number inference."""
import copy
import math

import cv2
import numpy as np


def gray_reviews(ocr, rgb, texts, remove_colour=False):
    jobs = []
    for text in texts[:512]:
        a, b, c, d = text["bbox"]
        patch = rgb[max(0, math.floor(b)):min(rgb.shape[0], math.ceil(d)),
                    max(0, math.floor(a)):min(rgb.shape[1], math.ceil(c))].copy()
        if not patch.size:
            continue
        if remove_colour:
            pixels = patch.astype(np.int16)
            patch[pixels.max(axis=2) - pixels.min(axis=2) > 25] = 255
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        padded = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        patch = cv2.resize(padded, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        jobs.append((text, cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)))
    if not jobs:
        return []
    result = ocr.engine.recognize_txt([patch for _, patch in jobs])
    if result.txts is None or result.scores is None or len(result.txts) != len(jobs) or len(result.scores) != len(jobs):
        raise ValueError("Gray recognizer returned incomplete results")
    return [{**text, "text": str(token), "score": float(score), "source": "gray_recognition"}
            for (text, _), token, score in zip(jobs, result.txts, result.scores) if float(score) >= .9]


def tile_starts(lo, hi, size=650, overlap=80):
    return sorted(set(range(lo, max(lo + 1, hi - size + 1), size - overlap)) |
                  {max(lo, hi - size)})


def merge_texts(texts):
    kept = []
    for text in sorted(texts, key=lambda t: t["score"], reverse=True):
        a, b, c, d = text["bbox"]
        duplicate = False
        for old in kept:
            e, f, g, h = old["bbox"]
            intersection = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
            union = (c - a) * (d - b) + (g - e) * (h - f) - intersection
            if union > 0 and intersection / union > .4:
                duplicate = True
                break
        if not duplicate:
            kept.append(text)
    return kept


def soft_crop(rgb, bbox):
    a, b, c, d = bbox
    if c - a < .8 * (d - b):
        return None
    x1, x2 = max(0, math.floor(a)), min(rgb.shape[1], math.ceil(c))
    y1, y2 = max(0, math.floor(b)), min(rgb.shape[0], math.ceil(d))
    patch = rgb[y1:y2, x1:x2]
    if not patch.size:
        return None
    pixels = patch.astype(np.int16)
    red = ((pixels[:, :, 0] > pixels[:, :, 1] + 10) &
           (pixels[:, :, 0] > pixels[:, :, 2] + 10))
    teal = ((pixels[:, :, 1] > pixels[:, :, 0] + 10) &
            (pixels[:, :, 2] > pixels[:, :, 0] + 10))
    ink = teal if teal.sum() >= red.sum() else red
    if ink.sum() < 5:
        return None
    cleaned = np.full(patch.shape, 255, np.uint8)
    cleaned[ink] = patch[ink]
    padded = cv2.copyMakeBorder(cleaned, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.resize(padded, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def supplement(primary, first, second, tolerance=2.0, require_number_style=True, *, trace=None):
    if trace is not None and not isinstance(trace, dict):
        raise ValueError('Supplement trace must be a dictionary')
    decisions = []

    def record(pin, reason):
        if trace is not None:
            decisions.append(dict(pin=copy.deepcopy(pin), reason=reason))

    result = copy.deepcopy(primary)
    occupied = {p["number"] for p in result}
    second_by_number = {}
    for pin in second:
        second_by_number.setdefault(pin["number"], []).append(pin)
    first_counts = {}
    for pin in first:
        first_counts[pin["number"]] = first_counts.get(pin["number"], 0) + 1
    proposals = []
    # Reject uncertain additions, never rewrite an existing minority-style number.
    alphabetic_style = require_number_style and all(
        len(view) >= 8 and sum(any(c.isalpha() for c in pin["number"]) for pin in view) / len(view) >= .9
        for view in (primary, first))
    for pin in first:
        choices = second_by_number.get(pin["number"], [])
        if pin["number"] in occupied or first_counts[pin["number"]] != 1 or len(choices) != 1:
            reason = ('occupied_number' if pin['number'] in occupied else
                      'duplicate_first_number' if first_counts[pin['number']] != 1 else
                      'missing_or_duplicate_second_number')
            record(pin, reason)
            continue
        if alphabetic_style and pin["number"].isdigit():
            record(pin, 'number_style')
            continue
        other = choices[0]
        if pin["name"] != other["name"] or math.dist(pin["point"], other["point"]) > tolerance:
            record(pin, 'views_disagree')
            continue
        if any(math.dist(pin["point"], old["point"]) <= tolerance for old in primary):
            record(pin, 'occupied_point')
            continue
        proposals.append(pin)
    for pin in proposals:
        if any(other is not pin and math.dist(pin["point"], other["point"]) <= tolerance
               for other in proposals):
            record(pin, 'proposal_point_collision')
            continue
        result.append(copy.deepcopy(pin))
        record(pin, 'added')
    if trace is not None:
        trace.update(decisions=decisions, alphabetic_style=alphabetic_style,
                     result=copy.deepcopy(result), views_are_not_independent=True)
    return result
