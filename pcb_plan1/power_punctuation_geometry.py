"""Experimental literal punctuation evidence; no power identity rewriting."""
import math
import re

import cv2
import numpy as np


LABEL = re.compile(r'(\d+)([.,])(\d+)(V)', re.IGNORECASE)


def voltage_punctuation_evidence(rgb, anchor):
    """Abstain unless isolated glyph counts and three raster thresholds agree."""
    text, box = anchor.get('text'), anchor.get('bbox')
    match = LABEL.fullmatch(text) if isinstance(text, str) else None
    if match is None or not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
        return None
    a, b, c, d = box
    if not (0 <= a < c <= rgb.shape[1] and 0 <= b < d <= rgb.shape[0]):
        return None
    if c-a > 256 or d-b > 96:
        return None
    patch = rgb[max(0, math.floor(b)-2):min(rgb.shape[0], math.ceil(d)+2),
                max(0, math.floor(a)-2):min(rgb.shape[1], math.ceil(c)+2)].astype(np.int16)
    expected = len(match[1])+len(match[3])+1
    evidence = []
    for threshold in (130, 170, 210):
        mask = ((patch[:, :, 2] >= patch[:, :, 0]-10)
                & (patch[:, :, 2] >= patch[:, :, 1]-10)
                & (patch.min(axis=2) < threshold))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        parts = [list(map(int, row)) for row in stats[1:]]
        if len(parts) != expected+1:
            return None
        height = float(np.median(sorted(p[3] for p in parts)[1:]))
        glyphs = sorted((p for p in parts if p[3] >= .7*height), key=lambda p: p[0])
        marks = [p for p in parts if p[3] < .5*height and p[2] <= .4*height]
        if len(glyphs) != expected or len(marks) != 1 or height < 8:
            return None
        if max(p[3] for p in glyphs)-min(p[3] for p in glyphs) > .25*height:
            return None
        mark = marks[0]
        left, right = glyphs[len(match[1])-1], glyphs[len(match[1])]
        if not (left[0]+left[2] <= mark[0] and mark[0]+mark[2] <= right[0]):
            return None
        baseline = float(np.median([p[1]+p[3]-1 for p in glyphs]))
        if max(abs(p[1]+p[3]-1-baseline) for p in glyphs) > .15*height:
            return None
        top, bottom = mark[1]-baseline, mark[1]+mark[3]-1-baseline
        if not -.25*height <= top <= .15*height:
            return None
        if .08*height <= bottom <= .4*height and mark[3] >= 2:
            punctuation = ','
        elif -.15*height <= bottom <= 0:
            punctuation = '.'
        else:
            return None
        evidence.append(dict(threshold=threshold, punctuation=punctuation,
                             glyph_height=height, baseline=baseline, mark_bbox=mark[:4]))
    choices = {e['punctuation'] for e in evidence}
    if len(choices) != 1:
        return None
    literal = match[1]+evidence[0]['punctuation']+match[3]+match[4]
    return dict(observed_literal=literal, thresholds=evidence,
                experimental=True, identity_rewrite_authorized=False)
