"""Read identities and terminal words on complete one-sided connector frames."""
from collections import Counter
import math
import re

import cv2

from .frame_body_inventory import observe_frame_bodies
from .power import _red_mask
from .source_frame_identity import _agree
from .source_terminal_glyphs import terminal_glyph_views, terminal_name_views

_REFERENCE = re.compile(r"(?:J\d{1,4}|[A-Z]{2,10}(?:-[A-Z]{2,10})+\d{1,4})")
_NUMBER = re.compile(r"(?:[A-Z]{0,2}\d{1,3})")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_./+#-]{0,23}")


def _number_strip_views(rgb, box, slot, pitch):
    x, y = slot["point"]
    a, _, c, _ = box
    left, right = map(round, (x+2, a-2) if slot["side"] == "left" else (c+2, x-2))
    top, bottom = round(y-.84*pitch), round(y-1)
    if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
        return None
    crop = rgb[top:bottom, left:right].copy()
    ink = _red_mask(crop)
    if not ink.any():
        return None
    crop[~ink] = 255
    padded = cv2.copyMakeBorder(crop, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return [cv2.resize(padded, None, fx=4, fy=4, interpolation=method)
            for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST)]


def observe_one_sided_connectors(rgb, ocr, *, number_strip_fallback=False):
    """Return image-only proposals, withholding ambiguous words and frames."""
    proposals = []
    height, width = rgb.shape[:2]
    if height * width > 16_000_000:
        return proposals
    for body in observe_frame_bodies(rgb)["bodies"]:
        banks = body["banks"]
        if body["ink_family"] != "red" or len(banks) != 1:
            continue
        bank = banks[0]
        if not bank["regular"] or bank["side"] not in {"left", "right"}:
            continue
        slots = bank["slots"]
        if not 8 <= len(slots) <= 32:
            continue
        box = body["bbox"]
        a, b, c, _ = box
        pitch = bank["pitch"]
        left, top = max(0, round(a-2*pitch)), max(0, round(b-2*pitch))
        right, bottom = min(width, round(c+2*pitch)), round(b-1)
        patch = rgb[top:bottom, left:right]
        if not patch.size:
            continue
        caption_views = [ocr._read(cv2.resize(patch, None, fx=scale, fy=scale,
                                               interpolation=cv2.INTER_CUBIC))
                         for scale in (2, 4)]
        captions = [{word["text"] for word in view
                     if word["score"] >= .94 and _REFERENCE.fullmatch(word["text"])}
                    for view in caption_views]
        if len(captions[0]) != 1 or captions[0] != captions[1]:
            continue
        ref = next(iter(captions[0]))
        jobs, rows = [], []
        for slot in slots:
            number = terminal_glyph_views(rgb, box, slot, slots)
            name = terminal_name_views(rgb, box, slot, slots)
            number_views = number[0] if number else None
            if name and not number_views and number_strip_fallback:
                number_views = _number_strip_views(rgb, box, slot, pitch)
            if number_views and name:
                rows.append((slot, .9 if number else .95))
                jobs.extend(number_views + name[0])
        if not jobs:
            continue
        readings = ocr.recognize_symbol_views(jobs)
        if len(readings) != 4 * len(rows):
            continue
        pins = []
        for index, (slot, number_floor) in enumerate(rows):
            number = readings[4*index:4*index+2]
            name = readings[4*index+2:4*index+4]
            if not _agree(number, number_floor) or not _agree(name, .9):
                continue
            identity, label = number[0]["text"].strip(), name[0]["text"].strip()
            if _NUMBER.fullmatch(identity) and _NAME.fullmatch(label):
                pins.append({"number": identity, "name": label, "point": slot["point"]})
        identities = Counter(pin["number"] for pin in pins)
        pins = [pin for pin in pins if identities[pin["number"]] == 1]
        if len(pins) >= math.ceil(.7 * len(slots)):
            proposals.append({"designator": ref, "type": "box", "bbox": box,
                              "pins": pins, "observed_slots": len(slots)})
    claims = Counter(item["designator"] for item in proposals)
    return [item for item in proposals if claims[item["designator"]] == 1]
