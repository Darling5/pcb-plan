"""Recover explicit exterior identity and independently read interior contacts."""
import copy
import math
import re

import cv2

from .ic_model_review import model_like
from .interior_dualrow_numbers import review_interior_dualrow_numbers
from .unanchored_boxes import discover_unanchored_boxes


REFERENCE = re.compile(r'[JP][1-9][0-9]{0,3}')


def _owns_label(text, body):
    try:
        a, b, c, d = body['bbox']
        x, y, z, w = text['bbox']
        if not all(math.isfinite(v) for v in (x, y, z, w)) or not x < z or not y < w:
            return False
        gap = b-w if w <= b else y-d if y >= d else -1
        return a <= (x+z)/2 <= c and 0 <= gap <= 72
    except (KeyError, TypeError, ValueError):
        return False


def agree_owned_labels(proposal, views, owners):
    """Both labels need two spatially consistent readings and exactly one owner."""
    if len(views) != 2:
        return None
    result = {}
    for role in ('reference', 'model'):
        chosen = []
        for view in views:
            eligible = []
            for word in view:
                token, score = word.get('text'), word.get('score')
                if (not isinstance(token, str) or not isinstance(score, (int, float)) or
                        not math.isfinite(score) or not .95 <= score <= 1):
                    continue
                is_ref = REFERENCE.fullmatch(token) is not None
                if (role == 'reference' and not is_ref or
                        role == 'model' and (is_ref or not model_like(token, set()))):
                    continue
                owned = [p for p in owners if _owns_label(word, p)]
                if len(owned) == 1 and owned[0] is proposal:
                    eligible.append(word)
            if len(eligible) != 1:
                return None
            chosen.append(eligible[0])
        first, second = chosen
        center = lambda w: [(w['bbox'][0]+w['bbox'][2])/2, (w['bbox'][1]+w['bbox'][3])/2]
        if first['text'] != second['text'] or math.dist(center(first), center(second)) > 3:
            return None
        result[role] = dict(text=first['text'], bbox=list(first['bbox']),
                            score=min(first['score'], second['score']))
    return result


def _exterior_views(rgb, proposal, ocr):
    a, b, c, d = proposal['bbox']
    left, right = max(0, math.floor(a)-12), min(rgb.shape[1], math.ceil(c)+12)
    regions = [(max(0, math.floor(b)-32), math.floor(b)-2),
               (math.ceil(d)+2, min(rgb.shape[0], math.ceil(d)+35))]
    views = []
    for interpolation in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
        words = []
        for top, bottom in regions:
            if bottom <= top:
                continue
            patch = cv2.resize(rgb[top:bottom, left:right], None, fx=3, fy=3,
                               interpolation=interpolation)
            for text in ocr._read(patch):
                x, y, z, w = text['bbox']
                words.append(dict(text, bbox=[left+x/3, top+y/3, left+z/3, top+w/3]))
        views.append(words)
    return views


def recover_interior_dualrow_connectors(detections, rgb, ocr):
    """Image-only, per-body atomic additions; no model or pin-order lookup."""
    report = dict(added=[], rejected=[], observations=[])
    candidates = [p for p in discover_unanchored_boxes(rgb, detections,
                  observed_dark_ink=True)['proposals']
                  if len(p['complete_leads']['left']) == len(p['complete_leads']['right']) >= 3
                  and not p['complete_leads']['top'] and not p['complete_leads']['bottom']]
    if len(candidates) > 8 or sum(len(p['complete_leads']['left'])*2 for p in candidates) > 160:
        return copy.deepcopy(detections), dict(report, budget_exceeded=True)
    result = copy.deepcopy(detections)
    # Passive/power nominal footprints do not own connector model/reference
    # labels. Existing rectangular devices still compete for exterior text.
    owners = candidates+[dict(bbox=p['bbox']) for p in detections
                         if p.get('type') in ('box', 'ic')]
    for proposal in candidates:
        try:
            views = _exterior_views(rgb, proposal, ocr)
            labels = agree_owned_labels(proposal, views, owners)
            if labels is None:
                report['rejected'].append(dict(bbox=proposal['bbox'], reason='exterior_label_conflict'))
                continue
            cid = labels['reference']['text']
            if cid in {p.get('designator') for p in result}:
                report['rejected'].append(dict(reference=cid, reason='existing_identity'))
                continue
            numbers = review_interior_dualrow_numbers(proposal, rgb, ocr.recognize_symbol_views)
            report['observations'].append(dict(reference=cid, labels=labels, number_review=numbers))
            if not numbers['accepted']:
                report['rejected'].append(dict(reference=cid, reason=numbers['reason']))
                continue
            a, b, c, d = proposal['bbox']
            result.append(dict(designator=cid, type='box', name=labels['model']['text'], value=None,
                               bbox=list(proposal['bbox']), centre=[(a+c)/2, (b+d)/2],
                               orientation='box', text_anchor=labels['reference'],
                               score=min(w['score'] for w in labels.values()),
                               pins=[dict(number=p['number'], name='', point=list(p['point']))
                                     for p in numbers['observations']],
                               interior_dualrow_image_evidence=True))
            report['added'].append(cid)
        except Exception as error:
            report['rejected'].append(dict(bbox=proposal['bbox'], reason='observation_failed',
                                           error_type=type(error).__name__))
    return result, report
