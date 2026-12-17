"""Observe interior numbers without supplying package order or component identity."""
import math
import re

import numpy as np

from .closed_connector_recovery import _views


def review_interior_dualrow_numbers(proposal, rgb, recognize):
    """Atomic local OCR evidence only; never create components or connections.

    Every terminal needs two agreeing, confident image readings. Missing glyphs,
    disagreements and duplicate numbers reject the complete observation. The
    observer deliberately has no catalogue, PDF, expected sequence or model ID.
    """
    report = dict(scope='interior_number_observations', accepted=False,
                  reason=None, observations=[], readings=[])

    def reject(reason):
        return dict(report, reason=reason)

    try:
        a, b, c, d = proposal['bbox']
        if (not all(math.isfinite(v) for v in (a, b, c, d)) or
                not 0 <= a < c < rgb.shape[1] or not 0 <= b < d < rgb.shape[0]):
            return reject('invalid_body')
        coverage = proposal['observed_edge_coverage']
        if (proposal.get('observed_ink_mode') != 'red_or_dark' or
                not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or
                not .98 <= coverage <= 1):
            return reject('unverified_observed_frame')
        banks = proposal['complete_leads']
        count = len(banks['left'])
        if banks['top'] or banks['bottom'] or not 3 <= count <= 80 or len(banks['right']) != count:
            return reject('unsupported_banks')
        if any(abs(l[1]-r[1]) > 1.5 for l, r in zip(banks['left'], banks['right'])):
            return reject('unaligned_banks')
        jobs, slots = [], []
        middle = (a+c)/2
        for side in ('left', 'right'):
            points = banks[side]
            if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in points):
                return reject('invalid_contacts')
            ys = [p[1] for p in points]
            gaps = np.diff(ys)
            pitch = float(np.median(gaps))
            if (not 8 <= pitch <= 64 or np.max(np.abs(gaps-pitch)) > 1.5 or
                    max(p[0] for p in points)-min(p[0] for p in points) > 2 or
                    any(not b < y < d for y in ys) or
                    any(not (p[0] < a if side == 'left' else p[0] > c) for p in points)):
                return reject('irregular_bank')
            left, right = ((math.ceil(a)+2, math.floor(middle)) if side == 'left'
                           else (math.ceil(middle)+1, math.floor(c)-1))
            for point in points:
                top, bottom = math.floor(point[1]-.4*pitch), math.ceil(point[1]+.4*pitch)+1
                if not 0 <= left < right <= rgb.shape[1] or not 0 <= top < bottom <= rgb.shape[0]:
                    return reject('truncated_cell')
                # A white or saturated pale background has max RGB near 255;
                # preserve the actual gray levels of black glyph antialiasing.
                gray = np.asarray(rgb)[top:bottom, left:right].max(axis=2)
                ink = gray < 245
                yy, xx = np.nonzero(ink)
                if not len(xx):
                    return reject('missing_glyph')
                if ink[0].any() or ink[-1].any() or ink[:, 0].any() or ink[:, -1].any():
                    return reject('glyph_touches_cell_boundary')
                bounds = [int(xx.min())-1, int(yy.min())-1, int(xx.max())+2, int(yy.max())+2]
                l, t, r, q = bounds
                patch = np.repeat(gray[t:q, l:r, None], 3, axis=2)
                jobs.extend(_views(patch))
                slots.append(dict(side=side, point=list(point),
                                  glyph_bbox=[left+l, top+t, left+r, top+q]))
    except (KeyError, TypeError, ValueError, IndexError):
        return reject('malformed_geometry')
    try:
        readings = recognize(jobs)
    except Exception as error:
        return dict(report, reason='ocr_failed', error_type=type(error).__name__)
    report['readings'] = readings
    if not isinstance(readings, list) or len(readings) != len(slots)*2:
        return reject('incomplete_readings')
    observed = []
    for i, slot in enumerate(slots):
        pair = readings[i*2:i*2+2]
        if any(not isinstance(r, dict) for r in pair):
            return reject('invalid_reading')
        token = pair[0].get('text')
        if (not isinstance(token, str) or not re.fullmatch(r'[1-9][0-9]{0,3}', token) or
                token != pair[1].get('text')):
            return reject('number_conflict')
        scores = [r.get('score') for r in pair]
        if any(not isinstance(s, (int, float)) or not math.isfinite(s) or not .95 <= s <= 1
               for s in scores):
            return reject('uncertain_number')
        observed.append(dict(slot, number=token, confidence=min(scores)))
    if len({o['number'] for o in observed}) != len(observed):
        return reject('duplicate_number')
    return dict(report, accepted=True, observations=observed)
