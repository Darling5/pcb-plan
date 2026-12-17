"""Read single-row header captions and exterior pin numerals from source pixels."""
import math
import re
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .rectangular_connector_anchors import slender_banks
from .unanchored_boxes import discover_unanchored_boxes

_REFERENCE = re.compile(r"[A-Z][A-Z0-9_-]{0,15}\d")
_MODEL = re.compile(r"[A-Z0-9_-]*1[X×](\d{1,2})", re.IGNORECASE)
_NUMBER = re.compile(r"[1-9]\d?")
_SIDE_REFERENCE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,15}\d")


def _digit_views(patch):
    patch = patch.copy()
    patch[~_red_mask(patch)] = 255
    padded = cv2.copyMakeBorder(patch,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255))
    return [cv2.resize(padded,None,fx=5,fy=5,interpolation=m)
            for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST)]


def _confirm_weak_digit(ocr, patch, value):
    red = _red_mask(patch)
    ys, xs = np.where(red)
    if not len(xs):
        return False
    crop = patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mono = np.repeat(np.where(red, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    padded = cv2.copyMakeBorder(mono, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    views = _digit_views(crop)
    views.extend(cv2.resize(padded, None, fx=5, fy=5, interpolation=mode)
                 for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST))
    reads = ocr.recognize_symbol_views(views)
    if len(reads) != 4 or any(_NUMBER.fullmatch(r["text"]) and r["text"] != value
                              for r in reads):
        return False
    return any(all(r["text"] == value and r["score"] >= .98 for r in pair)
               for pair in (reads[:2], reads[2:]))


def _caption(ocr, patch, pattern, floor):
    if not patch.size:
        return None
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    mask = (g > r+25) & (b > r+25) & (abs(g-b)<30)
    isolated = np.where(mask[..., None], patch, 255).astype(np.uint8)
    sets = []
    for scale in (2,4):
        view = cv2.resize(isolated, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sets.append({row["text"] for row in ocr._read(view)
                     if row["score"] >= floor and pattern.fullmatch(row["text"])})
    if all(len(words) == 1 for words in sets):
        first, second = (next(iter(words)) for words in sets)
        if first == second:
            return first
        if pattern is _MODEL:
            # OCR renders the printed row-count separator as either x or ×.
            def canonical(word):
                separator = pattern.fullmatch(word).start(1) - 1
                return word[:separator] + "x" + word[separator + 1:]

            if canonical(first) == canonical(second):
                return first
    return None


def observe_slender_headers(rgb, ocr, *, side_captions=False, digit_retry=False):
    height, width = rgb.shape[:2]
    if height*width > 16_000_000:
        return []
    frames = discover_unanchored_boxes(rgb, [], min_side=8)["proposals"]
    banks = slender_banks(frames)
    if side_captions:
        for frame in frames:
            leads = frame["complete_leads"]
            if len(leads["bottom"]) != 1 or leads["top"]:
                continue
            lateral = [side for side in ("left","right") if leads[side]]
            if len(lateral)!=1:
                continue
            side = lateral[0]
            lateral_only = dict(frame, complete_leads=dict(leads, bottom=[]))
            candidates = slender_banks([lateral_only])
            if candidates:
                banks.append(dict(candidates[0], mounting_point=leads["bottom"][0]))
    if len(banks)>16:
        return []
    proposals = []
    for bank in banks:
        side = bank["connector_bank"]
        slots = bank["complete_leads"][side]
        if not 4 <= len(slots) <= 40:
            continue
        a,b,c,d = bank["bbox"]
        pitch = bank["observed_pitch"]
        left,right = max(0,round(a-2*pitch)),min(width,round(c+2*pitch))
        mount = bank.get("mounting_point")
        if mount is None:
            ref = _caption(ocr,rgb[max(0,round(b-3*pitch)):round(b-1),left:right],_REFERENCE,.96)
            model = _caption(ocr,rgb[round(d+1):min(height,round(d+3*pitch)),left:right],_MODEL,.9)
            if side_captions and (not ref or not model):
                # KiCad generic connectors can print both captions beside the
                # bank, opposite the exposed lead array.
                x1, x2 = ((round(c + 2), min(width, round(c + 7 * pitch))) if side == "left"
                          else (max(0, round(a - 7 * pitch)), round(a - 2)))
                patch = rgb[round(b):round(d), x1:x2]
                ref = _caption(ocr, patch, _REFERENCE, .96)
                model = _caption(ocr, patch, _MODEL, .9)
            if not model or int(_MODEL.fullmatch(model)[1])!=len(slots):
                continue
        else:
            x1,x2 = ((round(c+3),min(width,round(c+10*pitch))) if side=="left"
                     else (max(0,round(a-10*pitch)),round(a-3)))
            patch = rgb[max(0,round(d-3*pitch)):min(height,round(d+1.5*pitch)),x1:x2]
            ref = _caption(ocr,patch,_SIDE_REFERENCE,.96)
            model_pattern = re.compile(rf"[A-Za-z]+{len(slots)}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+")
            model = _caption(ocr,patch,model_pattern,.96)
        if not ref or not model:
            continue
        rows,views = [],[]
        for x,y in slots:
            x1,x2 = map(round,(x-2,a-1) if side=="left" else (c+1,x+2))
            y1,y2 = round(y-.83*pitch),round(y-1)
            if not (0<=x1<x2<=width and 0<=y1<y2<=height):
                continue
            views.extend(_digit_views(rgb[y1:y2,x1:x2]))
            rows.append(([x,y], (x1,y1,x2,y2)))
        readings = ocr.recognize_symbol_views(views)
        if len(readings)!=2*len(rows):
            continue
        pins = []
        for (point, box), first, second in zip(rows,readings[::2],readings[1::2]):
            value = first["text"]
            if value != second["text"] or not _NUMBER.fullmatch(value) or int(value) > len(slots):
                continue
            low, high = sorted((first["score"], second["score"]))
            x1,y1,x2,y2 = box
            if low >= .94 or (digit_retry and low >= .7 and high >= .94
                              and _confirm_weak_digit(ocr, rgb[y1:y2,x1:x2], value)):
                pins.append({"number":value,"point":point})
        counts = Counter(pin["number"] for pin in pins)
        pins = [p for p in pins if counts[p["number"]]==1]
        if mount is not None:
            x,y = mount
            x1,x2 = round(x-.78*pitch),round(x-1)
            y1,y2 = round(d+1),round(y-1)
            if not (0<=x1<x2<=width and 0<=y1<y2<=height):
                continue
            patch = rgb[y1:y2,x1:x2]
            reads = ocr.recognize_symbol_views(
                [view for k in (1,3) for view in _digit_views(np.rot90(patch,k))])
            if len(reads)!=4 or any(r["text"]!="0" or r["score"]<.94 for r in reads):
                continue
            pins.append({"number":"0","point":list(mount),"side":"bottom"})
        if len(pins)>=math.ceil(.8*len(slots)):
            proposals.append({"designator":ref,"model":model,"bbox":bank["bbox"],
                              "side":side,"pins":pins})
    claims = Counter(p["designator"] for p in proposals)
    return [p for p in proposals if claims[p["designator"]]==1]
