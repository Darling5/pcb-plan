"""Reject component anchors only when red IC-number ink and lead geometry agree."""
import re

import numpy as np

from .power import _red_mask
from .visible_ic_pins import _horizontal_leads


def external_pin_number_indices(texts, rgb, boxes):
    red = _red_mask(rgb)
    dark = np.asarray(rgb).max(axis=2) < 190
    leads = []
    for box_index, original in enumerate(boxes):
        for vertical in (False, True):
            a, b, c, d = original
            box = [b, a, d, c] if vertical else original
            for side in ("left", "right"):
                edge = box[0] if side == "left" else box[2]
                for _, axis in _horizontal_leads(red.T if vertical else red, box, side):
                    leads.append((box_index, vertical, side, box, edge, axis))
    rejected = set()
    for index, text in enumerate(texts):
        if text.get("score", 0) < .85 or not re.fullmatch(r"[A-Za-z]{1,2}[0-9]{1,3}", text["text"].strip()):
            continue
        a, b, c, d = text["bbox"]
        left, right = max(0, int(np.floor(a))), min(rgb.shape[1], int(np.ceil(c)))
        top, bottom = max(0, int(np.floor(b))), min(rgb.shape[0], int(np.ceil(d)))
        foreground = dark[top:bottom, left:right]
        if foreground.sum() < 6 or (red[top:bottom, left:right] & foreground).sum() < .6 * foreground.sum():
            continue
        matches = []
        for box_index, vertical, side, box, edge, axis in leads:
            e, f, g, h = [b, a, d, c] if vertical else [a, b, c, d]
            cx, cy = (e + g) / 2, (f + h) / 2
            outside = edge - 60 <= cx < edge if side == "left" else edge < cx <= edge + 60
            if (outside and box[1] <= cy <= box[3] and
                    abs(h - axis) <= max(4, min(8, (h - f) * .5))):
                matches.append((box_index, vertical, side, axis))
        if len({match[0] for match in matches}) == 1:
            rejected.add(index)
    return rejected
