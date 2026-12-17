"""Read values between an observed resistor label and its proven body."""
import math
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .segment import ink_mask, is_resistance_value


def _overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _views(rgb, bounds, *, reject_clipped):
    a, b, c, d = bounds
    if not 0 <= a < c <= rgb.shape[1] or not 0 <= b < d <= rgb.shape[0]:
        return None
    crop = rgb[b:d, a:c]
    p = crop.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    text = ink_mask(crop).astype(bool) & ~_red_mask(crop) & ~green
    if text.sum() < 6:
        return None
    if reject_clipped and (text[0].any() or text[-1].any() or text[:, 0].any() or text[:, -1].any()):
        return None
    yy, xx = np.nonzero(text)
    x1, y1, x2, y2 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
    text = text[y1:y2, x1:x2]
    colour = np.full((y2-y1, x2-x1, 3), 255, dtype=np.uint8)
    colour[text] = crop[y1:y2, x1:x2][text]
    mono = np.full_like(colour, 255)
    mono[text] = 0
    return dict(images=[colour, mono], glyph_bounds=[a+x1, b+y1, a+x2, b+y2])


def _text_components(rgb):
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    mask = ink_mask(rgb).astype(bool) & ~_red_mask(rgb) & ~green
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return labels, stats


def value_region(rgb, item, *, text_components=None):
    if not item.get('small_owned_resistor_evidence') or item.get('value') not in (None, ''):
        return None
    label = (item.get('text_anchor') or {}).get('bbox')
    if label is None:
        return None
    a, b, c, d = label
    x1, y1, x2, y2 = item['bbox']
    if d <= y1:
        pad = (d-b)/2
        bounds = [math.floor(min(a, x1)-pad), math.ceil(d), math.ceil(max(c, x2)+pad), math.floor(y1)]
    elif b >= y2:
        pad = (d-b)/2
        bounds = [math.floor(min(a, x1)-pad), math.ceil(y2), math.ceil(max(c, x2)+pad), math.floor(b)]
    elif c <= x1:
        pad = (c-a)/2
        bounds = [math.ceil(c), math.floor(min(b, y1)-pad), math.floor(x1), math.ceil(max(d, y2)+pad)]
    elif a >= x2:
        pad = (c-a)/2
        bounds = [math.ceil(x2), math.floor(min(b, y1)-pad), math.floor(a), math.ceil(max(d, y2)+pad)]
    else:
        return None
    labels, stats = text_components if text_components is not None else _text_components(rgb)
    pad = max(2, math.ceil(min(c-a, d-b)/4))
    left, top, right, bottom = [bounds[0]-pad, bounds[1]-pad, bounds[2]+pad, bounds[3]+pad]
    if not 0 <= left < right <= rgb.shape[1] or not 0 <= top < bottom <= rgb.shape[0]:
        return None
    # Separate the already observed label by its interior pixels, not a guess
    # about where a value's clipped edge should have been.
    inset = max(1, min(3, math.floor(min(c-a, d-b)/4)))
    anchor_ids = set(np.unique(labels[math.ceil(b)+inset:math.floor(d)-inset,
                                      math.ceil(a)+inset:math.floor(c)-inset]))-{0}
    ids = set(np.unique(labels[top:bottom, left:right]))-{0}-anchor_ids
    if not ids:
        return None
    for index in ids:
        x, y, w, h, _ = stats[index]
        if x <= left or y <= top or x+w >= right or y+h >= bottom:
            return None
        if _overlaps([x, y, x+w, y+h], item['bbox']):
            return None
    x1 = min(int(stats[index][0]) for index in ids)
    y1 = min(int(stats[index][1]) for index in ids)
    x2 = max(int(stats[index][0]+stats[index][2]) for index in ids)
    y2 = max(int(stats[index][1]+stats[index][3]) for index in ids)
    mask = np.isin(labels[y1:y2, x1:x2], list(ids))
    colour = np.full((y2-y1, x2-x1, 3), 255, dtype=np.uint8)
    colour[mask] = rgb[y1:y2, x1:x2][mask]
    mono = np.full_like(colour, 255)
    mono[mask] = 0
    return dict(images=[colour, mono], glyph_bounds=[x1, y1, x2, y2], bounds=[left, top, right, bottom])


def _scaled(image, turn):
    image = np.ascontiguousarray(np.rot90(image, turn))
    image = cv2.copyMakeBorder(image, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def _agreed(pair, threshold):
    if len(pair) != 2 or any(not isinstance(r, dict) or not isinstance(r.get('text'), str)
                             or not isinstance(r.get('score'), (int, float)) or isinstance(r['score'], bool)
                             or not math.isfinite(r['score']) or not threshold <= r['score'] <= 1 for r in pair):
        return None
    words = [r['text'].strip() for r in pair]
    return words[0] if words[0] == words[1] else None


def withdraw_incomplete(detections):
    """Withdraw only experimental additions without an observed value."""
    withdrawn = [item['designator'] for item in detections
                 if item.get('small_owned_resistor_evidence') and item.get('value') in (None, '')]
    detections[:] = [item for item in detections
                     if not (item.get('small_owned_resistor_evidence') and item.get('value') in (None, ''))]
    return withdrawn


def recover_values(detections, rgb, reader):
    """Fill empty new-resistor fields only; do not infer electrical meaning of DNP."""
    report = {'updates': [], 'rejected': [], 'warnings': [], 'anchor_views': 0, 'value_views': 0}
    if not callable(reader):
        report['warnings'].append({'type': 'same_side_reader_unavailable'})
        return report
    counts = Counter(d['designator'] for d in detections)
    text_components = _text_components(rgb)
    candidates = []
    for item in detections:
        if item.get('type') != 'r' or counts[item['designator']] != 1:
            continue
        value = value_region(rgb, item, text_components=text_components)
        if value is None:
            continue
        if any(other is not item and _overlaps(value['glyph_bounds'], other['bbox']) for other in detections):
            report['rejected'].append({'component': item['designator'], 'reason': 'other_body_in_value_region'})
            continue
        if any(other is not item and other.get('text_anchor') and
               _overlaps(value['glyph_bounds'], other['text_anchor']['bbox']) for other in detections):
            report['rejected'].append({'component': item['designator'], 'reason': 'other_designator_in_value_region'})
            continue
        bounds = [math.floor(v) if i < 2 else math.ceil(v) for i, v in enumerate(item['text_anchor']['bbox'])]
        anchor = _views(rgb, bounds, reject_clipped=False)
        if anchor is not None:
            candidates.append((item, anchor, value))
    if len(candidates) > 16:
        report['warnings'].append({'type': 'same_side_region_budget'})
        return report
    if not candidates:
        return report
    views = [_scaled(image, turn) for _, anchor, _ in candidates for turn in range(4) for image in anchor['images']]
    try:
        readings = reader(views)
        report['anchor_views'] = len(views)
        if not isinstance(readings, list) or len(readings) != len(views):
            raise ValueError('Anchor length mismatch')
        selected = []
        for i, (item, _, value) in enumerate(candidates):
            turns = [turn for turn in range(4)
                     if _agreed(readings[i*8+turn*2:i*8+turn*2+2], .95) == item['designator']]
            if len(turns) == 1:
                selected.append((item, value, turns[0]))
            else:
                report['rejected'].append({'component': item['designator'], 'reason': 'ambiguous_anchor_orientation'})
        if not selected:
            return report
        views = [_scaled(image, turn) for _, value, turn in selected for image in value['images']]
        values = reader(views)
        report['value_views'] = len(views)
        if not isinstance(values, list) or len(values) != len(views):
            raise ValueError('Value length mismatch')
        updates = []
        for i, (item, value, turn) in enumerate(selected):
            word = _agreed(values[2*i:2*i+2], .98)
            if word is not None and (is_resistance_value(word) or word == 'DNP'):
                updates.append((item, word, value, turn, values[2*i:2*i+2]))
            else:
                report['rejected'].append({'component': item['designator'], 'reason': 'unconfirmed_value',
                                           'readings': values[2*i:2*i+2]})
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['warnings'].append({'type': 'same_side_reader_failed', 'error_type': type(error).__name__})
        return report
    for item, word, value, turn, pair in updates:
        item['value'] = word
        report['updates'].append(dict(component=item['designator'], value=word, rotation=turn,
                                      glyph_bounds=value['glyph_bounds'], readings=pair))
    return report
