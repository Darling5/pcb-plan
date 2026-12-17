"""Review pin numbers from isolated raw-red glyphs, never from package ordering."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .visible_ic_pins import NUMBER, _horizontal_leads


def read_isolated_number_texts(item, rgb, recognize, *, owned_points=None, trace=None):
    if trace is not None and not isinstance(trace, dict):
        raise ValueError('Isolated number trace must be a dictionary')
    red = _red_mask(rgb)
    jobs, slots = [], []
    box = item['bbox']
    for side in ('left', 'right'):
        leads = _horizontal_leads(red, box, side)
        for x, y in leads:
            if owned_points is not None and sum(math.dist(p, [x, y]) <= 2 for p in owned_points) != 1:
                continue
            edge = round(box[0] if side == 'left' else box[2])
            left, right = (edge-58, edge-5) if side == 'left' else (edge+5, edge+58)
            spacing = min((abs(y-other_y) for _, other_y in leads if abs(y-other_y) > 2), default=28)
            top, bottom = math.floor(y)-min(22, math.floor(.8*spacing)), math.floor(y)-2
            left, right = max(0, left), min(red.shape[1], right)
            top, bottom = max(0, top), min(red.shape[0], bottom)
            if right <= left or bottom <= top:
                continue
            mask = red[top:bottom, left:right]
            yy, xx = np.nonzero(mask)
            if len(xx) < 5 or xx.max()-xx.min() < 3 or yy.max()-yy.min() < 5:
                continue
            mask = mask[yy.min():yy.max()+1, xx.min():xx.max()+1]
            patch = np.full((*mask.shape, 3), 255, np.uint8)
            patch[mask] = 0
            patch = cv2.copyMakeBorder(patch, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                       value=(255, 255, 255))
            slots.append(dict(point=[x, y], bbox=[left+int(xx.min()), top+int(yy.min()),
                                                left+int(xx.max())+1, top+int(yy.max())+1]))
            for interpolation in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
                jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=interpolation))
            if len(jobs) >= 320:
                break
        if len(jobs) >= 320:
            break
    if not jobs:
        if trace is not None:
            trace.update(slots=[], readings=[], accepted_texts=[])
        return []
    words = recognize(jobs)
    if len(words) != len(jobs):
        raise ValueError('Isolated number OCR length mismatch')
    texts = []
    for i, slot in enumerate(slots):
        first, second = words[2*i:2*i+2]
        token = str(first.get('text', '')).strip()
        if (token == str(second.get('text', '')).strip()
                and NUMBER.fullmatch(token) and
                min(first.get('score', 0), second.get('score', 0)) >= .95):
            texts.append(dict(**slot, text=token, score=min(first['score'], second['score']),
                              source='isolated_red_number_consensus'))
    counts = Counter(t['text'] for t in texts)
    result = [t for t in texts if counts[t['text']] == 1]
    if trace is not None:
        trace.update(slots=copy.deepcopy(slots), readings=copy.deepcopy(words),
                     before_duplicate_filter=copy.deepcopy(texts), accepted_texts=copy.deepcopy(result))
    return result


def review_pin_numbers(item, pins, rgb, recognize, *, trace=None, supporting_views=None):
    if supporting_views is not None and not isinstance(supporting_views, dict):
        raise ValueError('Supporting number views must be a dictionary')
    result = copy.deepcopy(pins)
    texts = read_isolated_number_texts(item, rgb, recognize,
                                      owned_points=[p['point'] for p in pins], trace=trace)
    proposals = {}
    for text in texts:
        owners = [i for i, p in enumerate(pins) if math.dist(p['point'], text['point']) <= 2]
        if len(owners) == 1:
            proposals[owners[0]] = text['text']
    numbers = [proposals.get(i, p['number']) for i, p in enumerate(pins)]
    counts = Counter(numbers)
    changes = []
    vetoes = []
    for index, token in proposals.items():
        if token == pins[index]['number'] or counts[token] != 1:
            continue
        # Do not steal a number from an unchanged primary pin.
        if any(i != index and p['number'] == token for i, p in enumerate(pins)):
            continue
        if supporting_views is not None:
            old = pins[index]
            old_support, new_support = [], []
            for view, observations in supporting_views.items():
                nearby = [p for p in observations if math.dist(p['point'], old['point']) <= 2]
                if any(p['number'] == old['number'] and p['name'] == old['name'] for p in nearby):
                    old_support.append(view)
                if any(p['number'] == token for p in nearby):
                    new_support.append(view)
            # Context views share a recognizer; this is a disagreement veto, not independent proof.
            if len(old_support) >= 2 and not new_support:
                vetoes.append(dict(before=old['number'], proposed=token, point=list(old['point']),
                                   supporting_old_views=old_support, supporting_new_views=new_support))
                continue
        result[index]['number'] = token
        changes.append(dict(before=pins[index]['number'], after=token,
                            point=list(pins[index]['point'])))
    report = dict(changes=changes, reviewed_slots=len(texts))
    if supporting_views is not None:
        report.update(context_vetoes=vetoes, context_views_are_not_independent=True)
    return result, report


def recover_isolated_numbered_pins(item, primary, texts, rgb, recognize, *, trace=None):
    if trace is not None and not isinstance(trace, dict):
        raise ValueError('Isolated recovery trace must be a dictionary')
    from .visible_ic_pins import explicit_numbered_pins
    number_trace = {} if trace is not None else None
    numbers = read_isolated_number_texts(item, rgb, recognize, trace=number_trace)
    box = item['bbox']
    kept = []
    for text in texts:
        a, b, c, d = text['bbox']
        cx = (a+c)/2
        outside = box[0]-60 <= cx < box[0] or box[2] < cx <= box[2]+60
        replaced = outside and NUMBER.fullmatch(str(text.get('text', '')).strip()) and any(
            abs(d-n['bbox'][3]) <= 8 for n in numbers)
        if not replaced:
            kept.append(text)
    pixels = rgb.astype(np.int16)
    ink = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
           (pixels[:, :, 2] > pixels[:, :, 0]+25) & (pixels.max(axis=2) < 190))
    association_trace = {} if trace is not None else None
    candidates = explicit_numbered_pins(item, kept+numbers, _red_mask(rgb), label_ink=ink,
                                       trace=association_trace)
    result = copy.deepcopy(primary)
    added = []
    for pin in candidates:
        if any(pin['number'] == old['number'] or math.dist(pin['point'], old['point']) <= 2
               for old in result):
            continue
        result.append(copy.deepcopy(pin))
        added.append(copy.deepcopy(pin))
    if trace is not None:
        trace.update(number_observations=number_trace, pairing=association_trace,
                     original_texts=copy.deepcopy(texts), kept_texts=copy.deepcopy(kept),
                     output=copy.deepcopy(result))
    return result, dict(added=added, number_texts=len(numbers))
