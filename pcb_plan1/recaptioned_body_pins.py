"""Read pins on a previously unresolved body after its caption is verified."""

import math
import statistics
from collections import Counter

import numpy as np

from .edarace_bridge import edges_to_lines, parse_hypergraph
from .lead_owned_words import agreed_word, word_views
from .power import _red_mask
from .visible_ic_pins import LABEL, NUMBER, _horizontal_leads


def recover_recaptioned_body_pins(document, rgb, y_origin, box_origin, moves, recognize):
    refs = [target for source, target in moves.items()
            if source.startswith("UNRESOLVED_BODY_") and not document["pins"].get(target)]
    if not refs:
        return []
    red = _red_mask(rgb)
    r, g, b = np.moveaxis(rgb.astype(np.int16), 2, 0)
    teal = (g > r+25) & (b > r+25) & (np.maximum(g, b) < 190)
    green = (g > r+25) & (g > b+20)
    height, width = red.shape
    edges = [(key, a, b) for key, net in document["nets"].items()
             for a, b in edges_to_lines(net["edges"])]
    changes = []
    for ref in refs:
        a, b, c, d = document["components"][ref]["bbox"]
        box = [a, box_origin-d, c, box_origin-b]
        left, _, right, _ = map(round, box)
        middle = (left+right)//2
        rows, jobs = [], []
        for side, direction, face in (("left", -1, a), ("right", 1, c)):
            leads = _horizontal_leads(red, box, side, require_complete=True)
            if len(leads) > 12:
                continue
            for x, y in leads:
                iy = round(y)
                if direction < 0:
                    bounds = ([left-19, iy-16, left, iy], [left+2, iy-8, middle, iy+8])
                else:
                    bounds = ([right+1, iy-16, right+21, iy], [middle, iy-8, right-2, iy+8])
                glyphs = []
                for rect, mask in zip(bounds, (red, teal)):
                    x1, y1, x2, y2 = rect
                    glyph = word_views(rgb, rect, owned_ink=mask[y1:y2, x1:x2].copy())
                    if glyph:
                        glyphs.append(glyph)
                if len(glyphs) == 2:
                    rows.append((x, y, direction, direction*(x-face)))
                    jobs.extend(view for glyph in glyphs for view in glyph["views"])
        reads = recognize(jobs) if jobs else []
        if len(reads) != 4*len(rows):
            continue
        observed = []
        for index, row in enumerate(rows):
            first = 4*index
            number = agreed_word(reads[first:first+2], NUMBER)
            name = agreed_word(reads[first+2:first+4], LABEL)
            if number and name:
                observed.append((*row, number, name))
        if len(observed) < 4:
            continue
        typical = statistics.median(row[3] for row in observed)
        counts = Counter(row[4] for row in observed)
        recovered = {}
        for x, y, direction, length, number, name in observed:
            if abs(length-typical) > 2 or counts[number] != 1:
                continue
            pin = (x, y_origin-y)
            ix, iy = round(x), round(y)
            owners = set()
            if (8 <= ix < width-8 and 1 <= iy < height-1 and
                    green[iy-1:iy+2, ix+direction*np.arange(1,9)].any(axis=0).all()):
                owners = {key for key, u, v in edges
                          if min(math.dist(pin, u), math.dist(pin, v)) <= 1.5}
            recovered["pin_"+number] = dict(pinname=name, point=dict(x=pin[0], y=pin[1]))
            owner = None
            if len(owners) == 1:
                owner = owners.pop()
                net = document["nets"][owner]
                members = parse_hypergraph(net["hyperGraph"])
                net["hyperGraph"] = "(" + ",".join([*members, ref+"."+number]) + ")"
            changes.append(dict(component=ref, pin=number, net=owner))
        if recovered:
            document["pins"][ref] = recovered
    return changes
