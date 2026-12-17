"""Bounded visible-number crops for pin-bank proposals; no sequence inference."""
import math
import re

import cv2
import numpy as np

from .power import _red_mask


def views_without_frame(rgb, red, bounds, edge, side):
    """Remove measured frame columns while retaining glyphs touching the frame."""
    left, top, right, bottom = bounds
    if side not in ('left', 'right') or not (
            0 <= left < right <= red.shape[1] and 0 <= top < bottom <= red.shape[0]):
        return None
    region = red[top:bottom, left:right]
    walls = [j for j in range(region.shape[1]) if abs(left+j-edge) <= 4
             and region[:, j].mean() >= .92 and region[0, j] and region[-1, j]]
    if not walls or len(walls) > 5 or walls[-1]-walls[0]+1 != len(walls):
        return None
    low, high = (walls[-1]+1, region.shape[1]) if side == 'right' else (0, walls[0])
    yy, xx = np.nonzero(region[:, low:high])
    if len(xx) < 5 or yy.max()-yy.min() < 5 or yy.min() == 0 or yy.max() == len(region)-1:
        return None
    x1, x2 = low+xx.min(), low+xx.max()+1
    y1, y2 = yy.min(), yy.max()+1
    ink = region[y1:y2, x1:x2]
    raw = rgb[top+y1:top+y2, left+x1:left+x2].copy()
    raw[~ink] = 255
    mono = np.full_like(raw, 255)
    mono[ink] = 0
    return [cv2.resize(cv2.copyMakeBorder(view, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                        value=(255, 255, 255)), None,
                       fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for view in (raw, mono)]


def number_views(rgb, bank, row):
    """Return fixed color/mask views of complete red glyphs above one lead."""
    a, b = row["a"], row["b"]
    y = row["start"][1]
    # Exclude the lead's center row, not the character's possible descender.
    bounds = [a, math.floor(y - .85 * bank["pitch"]), b + 1, math.floor(y)]
    left, top, right, bottom = bounds
    if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
        return None
    crop = rgb[top:bottom, left:right]
    mask = _red_mask(crop).astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs = []
    for index, (x, yy, width, height, area) in enumerate(stats[1:], 1):
        if area < 3 or height < max(3, math.ceil(.3 * bank["pitch"])):
            continue
        if x == 0 or yy == 0 or x + width == mask.shape[1] or yy + height == mask.shape[0]:
            return None
        glyphs.append((index, x, yy, x + width, yy + height))
    if not glyphs or max(g[2] for g in glyphs) >= min(g[4] for g in glyphs):
        return None
    x1, y1 = min(g[1] for g in glyphs), min(g[2] for g in glyphs)
    x2, y2 = max(g[3] for g in glyphs), max(g[4] for g in glyphs)
    keep = np.isin(labels, [g[0] for g in glyphs])[y1:y2, x1:x2]
    color = np.full((y2 - y1, x2 - x1, 3), 255, np.uint8)
    color[keep] = crop[y1:y2, x1:x2][keep]
    mono = np.full_like(color, 255)
    mono[keep] = 0
    views = [cv2.resize(cv2.copyMakeBorder(v, 3, 3, 3, 3, cv2.BORDER_CONSTANT,
                                         value=(255, 255, 255)), None,
                        fx=4, fy=4, interpolation=cv2.INTER_CUBIC) for v in (color, mono)]
    return {"bounds": bounds, "glyph_bounds": [int(v) for v in (left + x1, top + y1, left + x2, top + y2)],
            "views": views}


def agreed_number(readings, existing=None):
    """Same recognizer, two preprocessing views: agreement is not independence."""
    if len(readings) != 2:
        return None
    tokens = [str(r["text"]).strip() for r in readings]
    if (tokens[0] != tokens[1] or not re.fullmatch(r"[0-9]{1,3}", tokens[0]) or
            any(not math.isfinite(r["score"]) or r["score"] < .9 for r in readings)):
        return None
    if existing is not None and tokens[0] != existing:
        return None
    return tokens[0]


def numbers_with_shared_orientation(readings_by_contact):
    """Resolve a rotation ambiguity only with another unambiguous numeral."""
    choices = [
        {turn: number for turn in range(4)
         if (number := agreed_number(readings[turn*2:turn*2+2])) is not None}
        for readings in readings_by_contact
    ]
    numbers = [set(contact.values()) for contact in choices]
    anchors = [set(contact) for contact, values in zip(choices, numbers) if len(values) == 1]
    if not anchors:
        return [None] * len(choices)
    shared = set.intersection(*anchors)
    if not shared:
        return [None] * len(choices)
    resolved = []
    for contact in choices:
        values = {contact[turn] for turn in shared if turn in contact}
        resolved.append(next(iter(values)) if len(values) == 1 else None)
    return resolved
