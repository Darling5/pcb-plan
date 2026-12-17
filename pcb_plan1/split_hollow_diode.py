"""Measure hollow diode outlines split by a visible axial centre stroke.

Returns geometry only: callers must separately establish type and ownership.
"""
import math
import re
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from .power import _red_mask


def propose_visible_owners(texts, geometries):
    """Propose exclusive visible D references; OCR recheck remains mandatory."""
    references = [t for t in texts if isinstance(t.get('text'), str)
                  and re.fullmatch(r'D[0-9]{1,4}', t['text']) and .98 <= t.get('score', 0) <= 1]
    if len(references) > 128 or len(geometries) > 256:
        raise ValueError('Diode ownership proposal budget exceeded')
    identities = Counter(t['text'] for t in references)
    plans = []
    for text in references:
        if identities[text['text']] != 1:
            continue
        a, b, c, d = text['bbox']
        center = [(a+c)/2, (b+d)/2]
        ranked = []
        for i, geometry in enumerate(geometries):
            x, y, z, w = geometry['body_bbox']
            if x <= center[0] <= z and y <= center[1] <= w:
                continue
            gap = math.hypot(max(0, a-z, x-c), max(0, b-w, y-d))
            distance = math.dist(center, [(x+z)/2, (y+w)/2])
            if gap <= 60 and distance <= 90:
                ranked.append((gap+.1*distance, i))
        ranked.sort()
        if not ranked or len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 12:
            continue
        plans.append({'reference': text['text'], 'anchor': text, 'geometry_index': ranked[0][1],
                      'cost': ranked[0][0], 'ocr_recheck_pending': True,
                      'type_resolved': False, 'prediction_modified': False})
    shared = Counter(p['geometry_index'] for p in plans)
    return [p for p in plans if shared[p['geometry_index']] == 1]


def measure_split_hollow_diode(rgb, axial, *, allow_terminal_hooks=False):
    if not isinstance(allow_terminal_hooks, bool):
        raise ValueError('Terminal hook mode must be boolean')
    a, b, c, d = axial['measured_body_bbox']
    if not all(isinstance(v, int) for v in (a, b, c, d)) or not 0 <= a < c <= rgb.shape[1] or not 0 <= b < d <= rgb.shape[0]:
        return None
    axis = axial['axis']
    if axis not in (0, 1) or len(axial['green_contacts']) != 2:
        return None
    mask = _red_mask(rgb[b:d, a:c]).astype(np.uint8)
    if axis == 0:
        mask = np.rot90(mask).copy()
    height, width = mask.shape
    if not 12 <= width <= 80 or not 10 <= height <= 80:
        return None
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    holes = [(cv2.contourArea(co), cv2.boundingRect(co)) for i, co in enumerate(contours)
             if hierarchy[0][i][3] >= 0 and cv2.contourArea(co) >= 8]
    if not (2 <= len(holes) <= 4 if allow_terminal_hooks else len(holes) == 2):
        return None
    middle = (width-1)/2
    candidates = []
    for reverse in (False, True):
        view = mask[::-1] if reverse else mask
        bands = []
        for y in np.flatnonzero(view.sum(axis=1) >= .8*width):
            if bands and y == bands[-1][-1]+1:
                bands[-1].append(int(y))
            else:
                bands.append([int(y)])
        if len(bands) != 2 or bands[0][0] > (max(1, .35*height) if allow_terminal_hooks else 1) or bands[1][-1] < height-2:
            continue
        tip, base = bands[0][-1], bands[1][0]
        if base-tip < 6 or max(map(len, bands)) > max(4, .25*height):
            continue
        core_holes = holes
        if allow_terminal_hooks:
            before_bar = view[:bands[0][0]]
            yy, xx = np.nonzero(before_bar)
            edge_width = max(3, .25*width)
            if any(abs(x-middle) > 1.5 and min(x, width-1-x) > edge_width for x in xx):
                continue
            core = view[bands[0][0]:bands[1][-1]+1].copy()
            contours, hierarchy = cv2.findContours(core, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            core_holes = [(cv2.contourArea(co), cv2.boundingRect(co)) for i, co in enumerate(contours)
                          if hierarchy[0][i][3] >= 0 and cv2.contourArea(co) >= 8] if hierarchy is not None else []
            if len(core_holes) > 2:
                pairs = []
                for first, second in combinations(range(len(core_holes)), 2):
                    one, two = core_holes[first], core_holes[second]
                    x1, y1, w1, h1 = one[1]
                    x2, y2, w2, h2 = two[1]
                    centers_pair = sorted((x1+(w1-1)/2, x2+(w2-1)/2))
                    if (not centers_pair[0] < middle-1 < middle+1 < centers_pair[1]
                            or abs(sum(centers_pair)-2*middle) > 2
                            or abs(y1-y2) > 2 or abs(y1+h1-y2-h2) > 2
                            or min(one[0], two[0])/max(one[0], two[0]) < .6):
                        continue
                    extra = [p for i, p in enumerate(core_holes) if i not in (first, second)]
                    if any(y+h-1 > tip-bands[0][0]+.5*(base-tip)
                           or not (x+w-1 <= middle or x >= middle)
                           for _, (x, y, w, h) in extra):
                        continue
                    pairs.append([one, two])
                if len(pairs) != 1:
                    continue
                core_holes = pairs[0]
        if len(core_holes) != 2 or min(h[0] for h in core_holes)/max(h[0] for h in core_holes) < .6:
            continue
        centers = sorted(x+(w-1)/2 for _, (x, y, w, h) in core_holes)
        if not centers[0] < middle-1 < middle+1 < centers[1]:
            continue
        center_columns = slice(max(0, round(middle)-1), min(width, round(middle)+2))
        if (view[tip:base+1, center_columns].any(axis=1)).mean() < .9:
            continue
        supported = True
        for y in range(tip+2, base):
            fraction = (y-tip)/(base-tip)
            for x in (middle*(1-fraction), middle+(width-1-middle)*fraction):
                lo, hi = max(0, round(x)-1), min(width, round(x)+2)
                if not view[y, lo:hi].any():
                    supported = False
        if not supported:
            continue
        # Filled bodies and rectangle outlines cannot replace the two cavities.
        if sum(h[0] for h in core_holes)/(width*(bands[1][-1]-bands[0][0]+1)) < .12:
            continue
        k_index = (1 if axis == 0 else 0) ^ int(reverse)
        points = sorted(axial['green_contacts'], key=lambda p: p[axis])
        candidates.append({'body_bbox': [a, b, c, d], 'axis': axis,
            'cathode_contact': list(points[k_index]), 'anode_contact': list(points[1-k_index]),
            'two_closed_cavities': True, 'axial_stroke_measured': True,
            'ownership_resolved': False, 'type_resolved': False, 'topology_authority': False})
    return candidates[0] if len(candidates) == 1 else None
