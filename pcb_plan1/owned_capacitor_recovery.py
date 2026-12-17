"""Recover independently measured, uniquely labelled capacitor bodies."""
import copy
import math
import re
from collections import Counter, defaultdict

import numpy as np

from .capacitor_contact_geometry import capacitor_contact_models
from .capacitor_geometry import find_capacitor_plates
from .passive_values import is_capacitance_value, recover_capacitor_values
from .same_side_resistor_values import _agreed, _scaled
from .segment import ink_mask
from .small_resistor_recovery import _gap


def label_views(rgb, bounds):
    a, b, c, d = bounds
    if not 0 <= a < c <= rgb.shape[1] or not 0 <= b < d <= rgb.shape[0]:
        return None
    crop = rgb[b:d, a:c]
    p = crop.astype(np.int16)
    symbol = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    glyph = ink_mask(crop).astype(bool) & ~symbol
    if glyph.sum() < 6 or glyph[0].any() or glyph[-1].any() or glyph[:, 0].any() or glyph[:, -1].any():
        return None
    yy, xx = np.nonzero(glyph)
    x1, y1, x2, y2 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
    mask = glyph[y1:y2, x1:x2]
    colour = np.full((y2-y1, x2-x1, 3), 255, dtype=np.uint8)
    colour[mask] = crop[y1:y2, x1:x2][mask]
    mono = np.full_like(colour, 255)
    mono[mask] = 0
    return dict(images=[colour, mono], glyph_bounds=[a+x1, b+y1, a+x2, b+y2])


def recover_clean_value_hints(additions, detections, rgb, ocr, unconfirmed):
    report = {'updates': [], 'rejected': [], 'warnings': [], 'views': 0}
    by_id = {item['designator']: item for item in additions}
    candidates = []
    for row in unconfirmed:
        item = by_id.get(row['component'])
        if item is None or item.get('value') is not None:
            continue
        anchor = item['text_anchor']['bbox']
        centre = [(anchor[i]+anchor[i+2])/2 for i in (0, 1)]
        hints = [text for view in row['views'] for text in view['texts']
                 if _agreed([text, text], .98) is not None and is_capacitance_value(text['text']) and
                 math.dist(centre, [(text['bbox'][i]+text['bbox'][i+2])/2 for i in (0, 1)]) <= row['radius']]
        if not hints or len({h['text'].strip() for h in hints}) != 1:
            continue
        first = [(hints[0]['bbox'][i]+hints[0]['bbox'][i+2])/2 for i in (0, 1)]
        if any(math.dist(first, [(h['bbox'][i]+h['bbox'][i+2])/2 for i in (0, 1)]) > 5 for h in hints):
            continue
        hint = max(hints, key=lambda h: h['score'])
        b = hint['bbox']
        view = label_views(rgb, [math.floor(b[0])-2, math.floor(b[1])-2, math.ceil(b[2])+2, math.ceil(b[3])+2])
        if view is None:
            continue
        box = view['glyph_bounds']
        blockers = [d['bbox'] for d in [*detections, *additions]]
        blockers += [d['text_anchor']['bbox'] for d in [*detections, *additions] if d.get('text_anchor')]
        if any(min(box[2], b[2]) > max(box[0], b[0]) and min(box[3], b[3]) > max(box[1], b[1]) for b in blockers):
            report['rejected'].append({'component': item['designator'], 'reason': 'value_glyph_owner_conflict'})
            continue
        candidates.append((item, hint, view))
    if not candidates:
        return report
    if len(candidates) > 16:
        report['warnings'].append({'type': 'owned_capacitor_clean_value_budget'})
        return report
    images = [_scaled(image, item['owned_capacitor_label_rotation'])
              for item, _, view in candidates for image in view['images']]
    try:
        readings = ocr.recognize_symbol_views(images)
        report['views'] = len(images)
        if not isinstance(readings, list) or len(readings) != len(images):
            raise ValueError('Clean capacitor value batch length mismatch')
        updates = []
        for i, (item, hint, view) in enumerate(candidates):
            word = _agreed(readings[2*i:2*i+2], .98)
            if word == hint['text'].strip() and is_capacitance_value(word):
                updates.append((item, word, view, readings[2*i:2*i+2]))
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['warnings'].append({'type': 'owned_capacitor_clean_value_failed', 'error_type': type(error).__name__})
        return report
    for item, word, view, pair in updates:
        item['value'] = word
        report['updates'].append(dict(component=item['designator'], value=word,
                                      glyph_bounds=view['glyph_bounds'], readings=pair))
    return report


def recover_owned_capacitors(detections, texts, rgb, ocr):
    result = list(detections)
    report = {'added': [], 'rejected': [], 'warnings': [], 'label_views': 0}
    reader = getattr(ocr, 'recognize_symbol_views', None)
    if not callable(reader):
        report['warnings'].append({'type': 'owned_capacitor_reader_unavailable'})
        return result, report
    plates = find_capacitor_plates(rgb)
    if len(plates) > 256:
        report['warnings'].append({'type': 'owned_capacitor_plate_budget'})
        return result, report
    models = capacitor_contact_models(rgb, allow_plate_join_flare=True)
    claims = Counter(tuple(m['body_bbox']) for m in models)
    available = {tuple(m['body_bbox']): m for m in models
                 if claims[tuple(m['body_bbox'])] == 1 and not any(
                     min(m['body_bbox'][2], d['bbox'][2]) > max(m['body_bbox'][0], d['bbox'][0]) and
                     min(m['body_bbox'][3], d['bbox'][3]) > max(m['body_bbox'][1], d['bbox'][1])
                     for d in detections)}
    known = {d['designator'] for d in detections}
    observations = []
    for text in texts:
        key, score = text.get('text', '').strip(), text.get('score', 0)
        if (key in known or not re.fullmatch(r'C[0-9]+[A-Za-z]?', key)
                or isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not .98 <= score <= 1):
            continue
        label = text['bbox']
        centre = [(label[i]+label[i+2])/2 for i in (0, 1)]
        costs = sorted((_gap(p['bbox'], label)+.1*math.dist(centre, p['centre']), i)
                       for i, p in enumerate(plates) if _gap(p['bbox'], label) <= 40
                       and math.dist(centre, p['centre']) <= 70)
        if (not costs or tuple(plates[costs[0][1]]['bbox']) not in available or
                len(costs) > 1 and costs[1][0]-costs[0][0] < 6):
            continue
        bounds = [math.floor(label[0])-2, math.floor(label[1])-2,
                  math.ceil(label[2])+2, math.ceil(label[3])+2]
        view = label_views(rgb, bounds)
        if view is None:
            continue
        if any(min(view['glyph_bounds'][2], d['bbox'][2]) > max(view['glyph_bounds'][0], d['bbox'][0]) and
               min(view['glyph_bounds'][3], d['bbox'][3]) > max(view['glyph_bounds'][1], d['bbox'][1])
               for d in detections):
            continue
        observations.append(dict(key=key, text=text, plate=costs[0][1], cost=costs[0][0], view=view))
    if len(observations) > 16:
        report['warnings'].append({'type': 'owned_capacitor_label_budget'})
        return result, report
    if not observations:
        return result, report
    views = [_scaled(image, turn) for row in observations for turn in range(4) for image in row['view']['images']]
    try:
        readings = reader(views)
        report['label_views'] = len(views)
        if not isinstance(readings, list) or len(readings) != len(views):
            raise ValueError('Owned capacitor label batch length mismatch')
        confirmed = []
        for i, row in enumerate(observations):
            turns = [turn for turn in range(4) if _agreed(readings[i*8+turn*2:i*8+turn*2+2], .98) == row['key']]
            if len(turns) == 1:
                row['rotation'] = turns[0]
                confirmed.append(row)
            else:
                report['rejected'].append({'component': row['key'], 'reason': 'unconfirmed_label'})
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['warnings'].append({'type': 'owned_capacitor_label_failed', 'error_type': type(error).__name__})
        return result, report
    by_key, by_plate = defaultdict(list), defaultdict(list)
    for row in observations:
        by_key[row['key']].append(row)
        by_plate[row['plate']].append(row)
    additions = []
    for key in dict.fromkeys(row['key'] for row in confirmed):
        if len({r['plate'] for r in by_key[key]}) != 1:
            report['rejected'].append({'component': key, 'reason': 'multiple_body_claims'})
            continue
        row = min((r for r in confirmed if r['key'] == key), key=lambda r: r['cost'])
        if any(r['key'] != key and r['cost']-row['cost'] < 6 for r in by_plate[row['plate']]):
            continue
        model = available[tuple(plates[row['plate']]['bbox'])]
        contacts = copy.deepcopy(model['contacts'])
        if model['orientation'] == 'v':
            contacts.reverse()
        box = list(model['body_bbox'])
        additions.append(dict(designator=key, type='c', name=None, value=None, bbox=box,
                              output_bbox=list(box), centre=list(model['centre']), orientation=model['orientation'],
                              text_anchor=copy.deepcopy(row['text']), score=float(row['text']['score']),
                              owned_capacitor_label_rotation=row['rotation'],
                              visible_passive_pins=True, owned_plate_capacitor_evidence=copy.deepcopy(model),
                              pins=[{'number': str(i+1), 'name': str(i+1), 'point': point}
                                    for i, point in enumerate(contacts)]))
    value_review = recover_capacitor_values(additions, rgb, ocr, max_components=16,
                                             anchor_scaled_distance=True, record_unconfirmed=True)
    report['value_review'] = value_review
    report['warnings'].extend(value_review['warnings'])
    clean = recover_clean_value_hints(additions, detections, rgb, ocr, value_review.get('unconfirmed', []))
    report['clean_value_review'] = clean
    report['warnings'].extend(clean['warnings'])
    for item in additions:
        if item['value'] is None:
            report['rejected'].append({'component': item['designator'], 'reason': 'unconfirmed_value'})
            continue
        result.append(item)
        report['added'].append({'component': item['designator'], 'bbox': item['bbox'],
                                'pins': item['pins'], 'value': item['value']})
    return result, report
