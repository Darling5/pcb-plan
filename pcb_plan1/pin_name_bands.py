"""Infer repeated horizontal label alignment from visible text and lead endpoints."""
import math
import re

import numpy as np

from .visible_ic_pins import LABEL, _horizontal_leads


def horizontal_name_bands(item, texts, red):
    box = item['bbox']
    bands = {}
    for side in ('left', 'right'):
        edge = box[0] if side == 'left' else box[2]
        leads = _horizontal_leads(red, box, side, require_complete=True)
        if len(leads) < 3:
            continue
        length = float(np.median([abs(x-edge) for x, _ in leads]))
        candidates = []
        for text in texts:
            token = str(text.get('text', '')).strip()
            if text.get('score', 0) < .8 or not LABEL.fullmatch(token) or not re.search('[A-Za-z]', token):
                continue
            a, b, c, d = text['bbox']
            offset = a-edge if side == 'left' else edge-c
            cy, height = (b+d)/2, d-b
            if not 0 <= offset <= min((box[2]-box[0])/4, length+height):
                continue
            if side == 'left' and (a+c)/2 > (box[0]+box[2])/2:
                continue
            if side == 'right' and (a+c)/2 < (box[0]+box[2])/2:
                continue
            owners = [y for _, y in leads if abs(y-cy) <= max(3, min(8, height*.4))]
            if len(owners) == 1:
                candidates.append((offset, owners[0]))
        clusters = []
        for offset, _ in candidates:
            group = [(x, y) for x, y in candidates if abs(x-offset) <= 2]
            owners = {y for _, y in group}
            if len(owners) >= 3 and len(owners) == len(group):
                centre = float(np.median([x for x, _ in group]))
                if not any(abs(centre-old) <= 2 for old in clusters):
                    clusters.append(centre)
        if len(clusters) == 1 and math.isfinite(clusters[0]):
            bands[side] = clusters[0]
    return bands
