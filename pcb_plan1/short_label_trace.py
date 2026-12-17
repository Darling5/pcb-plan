"""Observe short neutral labels and unique pixel paths; never merge networks."""
from collections import Counter
import math
import re

import cv2
import numpy as np

from .pixel_wire_trace import skeletonize, trace_contact


def review_short_labels(rgb, observation, recognize):
    """Re-read only uniquely attached candidates; still does not merge labels."""
    candidates = [r for r in observation['candidates'] if r['unique_terminal'] is not None]
    if len(candidates) > 128:
        raise ValueError('Short label OCR budget exceeded')
    jobs = []
    for row in candidates:
        a, b, c, d = row['bbox']
        patch = rgb[max(0, math.floor(b)):min(len(rgb), math.ceil(d)),
                    max(0, math.floor(a)):min(rgb.shape[1], math.ceil(c))].copy()
        colours = patch.astype(np.int16)
        green = (colours[:, :, 1] > colours[:, :, 0]+25) & (colours[:, :, 1] > colours[:, :, 2]+15)
        patch[green] = 255
        patch = cv2.copyMakeBorder(patch, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        jobs.extend(cv2.resize(patch, None, fx=4, fy=4, interpolation=mode)
                    for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST))
    readings = recognize(jobs) if jobs else []
    if len(readings) != len(jobs):
        raise ValueError('Short label OCR result count differs')
    reviewed = []
    for i, row in enumerate(candidates):
        pair = readings[2*i:2*i+2]
        token = pair[0].get('text')
        eligible = token if (isinstance(token, str) and re.fullmatch(r'[A-Za-z][0-9]', token)
                            and pair[1].get('text') == token and
                            all(isinstance(r.get('score'), (int, float)) and .9 <= r['score'] <= 1 for r in pair)) else None
        reviewed.append(dict(row, readings=pair, eligible_label=eligible, recognition_recheck_pending=False))
    return {'candidates': reviewed, 'network_mutation_authorized': False,
            'scope_review_pending': True, 'prediction_modified': False}


def inspect_short_labels(rgb, texts, pins, max_candidates=128):
    words = [t for t in texts if isinstance(t.get('text'), str)
             and re.fullmatch(r'[A-Za-z][0-9]', t['text']) and t.get('score', 0) >= .5]
    counts = Counter(t['text'] for t in words)
    words = [t for t in words if counts[t['text']] >= 2]
    if len(words) > max_candidates or not 1 <= max_candidates <= 128:
        raise ValueError('Short label observation budget exceeded')
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+15))
    height, width = green.shape
    result = []
    for text in words:
        a, b, c, d = text['bbox']
        if not 10 <= c-a <= 80 or not 8 <= d-b <= 45:
            continue
        x0, x1 = max(0, math.floor(a)), min(width, math.ceil(c))
        y0, y1 = max(0, math.floor(b)), min(height, math.ceil(d))
        patch = pixels[y0:y1, x0:x1]
        ink = (patch.min(axis=2) < 180) & ~green[y0:y1, x0:x1]
        neutral = (patch.max(axis=2)-patch.min(axis=2) <= 25) & ink
        if ink.sum() < 5 or neutral.sum()/ink.sum() < .7:
            continue
        rows = [y for y in range(max(0, math.floor(b+.6*(d-b))), min(height, math.ceil(d)+4))
                if green[y, x0:x1].mean() >= .7]
        if not rows or max(rows)-min(rows) > 3:
            continue
        baseline = round(sum(rows)/len(rows))
        left, right = max(0, x0-240), min(width, x1+240)
        top, bottom = max(0, y0-64), min(height, y1+64)
        raw = green[top:bottom, left:right]
        skeleton = skeletonize(raw)
        traces, owners = [], []
        for side in ('left', 'right'):
            trace = trace_contact(skeleton, raw, [(a+c)/2-left, baseline-top], side)
            path = [[x+left, y+top] for x, y in trace['path']]
            trace['path'] = path
            trace['crossings'] = [[x+left, y+top] for x, y in trace['crossings']]
            if trace.get('junction'):
                x, y = trace['junction']['point']
                trace['junction']['point'] = [x+left, y+top]
            trace['side'] = side
            trace['owners'] = []
            if trace['reason'] == 'endpoint' and path and not trace['crossings']:
                x, y = path[-1]
                if left < x < right-1 and top < y < bottom-1:
                    trace['owners'] = [p['member'] for p in pins if math.dist(p['point'], [x, y]) <= 2.5]
                    if len(trace['owners']) == 1:
                        owners.extend(trace['owners'])
            traces.append(trace)
        result.append({'raw_text': text['text'], 'bbox': list(text['bbox']),
                       'traces': traces, 'unique_terminal': owners[0] if len(owners) == 1 else None,
                       'recognition_recheck_pending': True, 'network_mutation_authorized': False})
    return {'candidates': result, 'network_mutation_authorized': False, 'prediction_modified': False}
