"""Opt-in large-bank recovery, with bounded reads and transactional additions."""
import math

import cv2
import numpy as np

from .large_pin_bank_consensus import propose_large_bank_pins
from .oriented_pin_review import restore_box
from .pin_bank_viewports import bank_viewports
from .power import _red_mask
from .segment import _rectangle_red_coverage
from .visible_ic_pins import pin_box_reference_credible


def confirmed_literal(expected, readings):
    return bool(isinstance(expected, str) and expected and len(readings) == 4 and all(
        r.get('text') == expected and type(r.get('score')) in (int, float)
        and math.isfinite(r['score']) and .9 <= r['score'] <= 1 for r in readings))


def direct_word_readings(rgb, proposal, ocr):
    engine = ocr.engine
    state = {key: getattr(engine, key) for key in ('use_det', 'use_cls', 'use_rec')}
    by_turn = {e['turn']: e for e in proposal['supporting_evidence']}
    readings = []
    try:
        for turn in (1, 3):
            box = by_turn[turn]['name_word']['bbox']
            a, b = max(0, math.floor(box[0])-2), max(0, math.floor(box[1])-2)
            c, d = min(rgb.shape[1], math.ceil(box[2])+2), min(rgb.shape[0], math.ceil(box[3])+2)
            patch = np.ascontiguousarray(np.rot90(rgb[b:d, a:c], turn))
            gray = cv2.cvtColor(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            for variant in (patch, gray):
                view = cv2.resize(variant, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                result = engine(cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
                                use_det=False, use_cls=True, use_rec=True)
                texts, scores = getattr(result, 'txts', None), getattr(result, 'scores', None)
                if texts is None or scores is None or len(texts) != 1 or len(scores) != 1:
                    raise ValueError('Incomplete direct word read')
                readings.append(dict(text=str(texts[0]), score=float(scores[0]), turn=turn))
    finally:
        engine.update_params(**state)
    return readings


def observe_bank_views(rgb, plan, ocr):
    views = []
    for viewport in plan['plans']:
        a, b, c, d = viewport['bbox']
        for turn in viewport['rotation_turns']:
            patch = np.ascontiguousarray(np.rot90(rgb[b:d, a:c], turn))
            patch = cv2.resize(patch, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            words = []
            for text in ocr._read(patch):
                local = restore_box([v/3 for v in text['bbox']], c-a, d-b, turn)
                words.append(dict(text=text['text'], score=text['score'],
                                  bbox=[local[0]+a, local[1]+b, local[2]+a, local[3]+b]))
            views.append(dict(side=viewport['side'], crop_bbox=viewport['bbox'], turn=turn, words=words))
    return views


def recover_large_pin_banks(detections, rgb, ocr):
    report = dict(boxes_examined=0, pins_added=0, additions=[], warnings=[], reviews=[])
    if not callable(getattr(ocr, '_read', None)) or not callable(getattr(ocr, 'engine', None)):
        report['warnings'].append(dict(type='large_bank_reader_unavailable'))
        return report
    red = _red_mask(rgb)
    dark = rgb.max(axis=2) < 190
    jobs = []
    for item in detections:
        if item.get('type') != 'box' or str(item.get('designator', '')).startswith('UNRESOLVED'):
            continue
        a, b, c, d = item['bbox']
        if max(c-a, d-b) <= 400 or _rectangle_red_coverage(red, item['bbox']) < .95:
            continue
        if not pin_box_reference_credible(item, red, dark, allow_lateral=True):
            report['warnings'].append(dict(type='large_bank_untrusted_reference', designator=item.get('designator')))
            continue
        plan = bank_viewports(item['bbox'], (rgb.shape[1], rgb.shape[0]))
        if plan['budget_exceeded']:
            report['warnings'].append(dict(type='large_bank_viewport_budget_exceeded'))
            return report
        jobs.append((item, plan))
    if len(jobs) > 4 or sum(len(p['rotation_turns']) for _, plan in jobs for p in plan['plans']) > 64:
        report['warnings'].append(dict(type='large_bank_image_budget_exceeded'))
        return report
    plans = []
    try:
        for item, plan in jobs:
            report['boxes_examined'] += 1
            observed = observe_bank_views(rgb, plan, ocr)
            result = propose_large_bank_pins(item, rgb, observed)
            plans.append((item, result['proposals']))
        if sum(len(pins) for _, pins in plans) > 16:
            report['warnings'].append(dict(type='large_bank_word_budget_exceeded'))
            return report
        accepted = []
        for item, pins in plans:
            selected = []
            for pin in pins:
                readings = direct_word_readings(rgb, pin, ocr)
                confirmed = confirmed_literal(pin['name'], readings)
                report['reviews'].append(dict(designator=item['designator'], number=pin['number'],
                                               name=pin['name'], readings=readings, confirmed=confirmed))
                if confirmed:
                    selected.append({k: pin[k] for k in ('number', 'name', 'point')})
            accepted.append((item, selected))
    except Exception as error:
        report['warnings'].append(dict(type='large_bank_review_failed', error_type=type(error).__name__))
        return report
    for item, pins in accepted:
        if pins:
            item.setdefault('pins', []).extend(pins)
            report['pins_added'] += len(pins)
            report['additions'].append(dict(designator=item['designator'], pins=pins))
    return report
