"""Recover small resistors from exclusive text and complete image contacts."""
import copy
import math
import re
from collections import defaultdict

import cv2
import numpy as np

from .power import _red_mask
from .resistor_contact_geometry import rectangular_resistor_contacts


def _gap(a, b):
    return math.hypot(max(0, a[0]-b[2], b[0]-a[2]), max(0, a[1]-b[3], b[1]-a[3]))


def _small_bodies(rgb, *, include_standard=False):
    if not isinstance(include_standard, bool):
        raise ValueError('Standard resistor body mode must be boolean')
    red = _red_mask(rgb).astype(np.uint8)
    contours, hierarchy = cv2.findContours(red, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    bodies = set()
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        small, large = sorted((w, h))
        if (6 <= small and (small < 12 or include_standard and small <= 45)
                and 20 <= large <= 120 and 1.5 <= large/small <= 5
                and cv2.contourArea(contour)/(w*h) >= .83):
            bodies.add((x, y, x+w, y+h))
    if len(bodies) > 128:
        return []
    return sorted(bodies)


def small_resistor_models(rgb, *, bodies=None):
    """Discover globally; no annotation centres or designator lookups."""
    if bodies is None:
        bodies = _small_bodies(rgb)
    models = []
    for a, b, c, d in sorted(bodies):
        margin = 3*max(c-a, d-b)
        left, top = max(0, a-margin), max(0, b-margin)
        right, bottom = min(rgb.shape[1], c+margin), min(rgb.shape[0], d+margin)
        crop = rgb[top:bottom, left:right]
        centre = [(a+c-1)/2-left, (b+d-1)/2-top]
        model = rectangular_resistor_contacts(crop, centre, [0, 0, crop.shape[1], crop.shape[0]])
        if model is None:
            continue
        model = copy.deepcopy(model)
        box = model['body_bbox']
        model['body_bbox'] = [box[0]+left, box[1]+top, box[2]+left, box[3]+top]
        if model['body_bbox'] != [a, b, c, d]:
            continue
        for contact in model['contacts']:
            for key in ('point', 'green_contact'):
                contact[key] = [contact[key][0]+left, contact[key][1]+top]
        models.append(model)
    return models


def recover_small_owned_resistors(detections, texts, rgb, *, include_standard=False):
    """Return a new list; preserve all pre-existing detections and values."""
    result = copy.deepcopy(detections)
    report = {'added': [], 'rejected': [], 'model_count': 0}
    bodies = _small_bodies(rgb, include_standard=include_standard)
    models = small_resistor_models(rgb, bodies=bodies)
    report['model_count'] = len(models)
    known = {d['designator'] for d in detections}
    available = {}
    for model in models:
        box = model['body_bbox']
        if any(min(box[2], d['bbox'][2]) > max(box[0], d['bbox'][0])
               and min(box[3], d['bbox'][3]) > max(box[1], d['bbox'][1]) for d in detections):
            continue
        available[tuple(box)] = model
    observations = []
    for text in texts:
        key = text.get('text', '').strip()
        score = text.get('score', 0)
        if (key in known or not re.fullmatch(r'R[0-9]+[A-Za-z]?', key)
                or not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or not .98 <= score <= 1):
            continue
        label = text['bbox']
        centre = [(label[i]+label[i+2])/2 for i in (0, 1)]
        costs = []
        for index, box in enumerate(bodies):
            if (min(box[2], label[2]) > max(box[0], label[0])
                    and min(box[3], label[3]) > max(box[1], label[1])):
                continue
            distance = math.dist(centre, [(box[i]+box[i+2])/2 for i in (0, 1)])
            gap = _gap(label, box)
            if gap <= 45 and distance <= 70:
                costs.append((gap+.1*distance, index))
        costs.sort()
        if (costs and tuple(bodies[costs[0][1]]) in available
                and (len(costs) == 1 or costs[1][0]-costs[0][0] >= 6)):
            observations.append(dict(key=key, text=text, cost=costs[0][0], model=costs[0][1]))
    by_key, by_body = defaultdict(list), defaultdict(list)
    for row in observations:
        by_key[row['key']].append(row)
        by_body[row['model']].append(row)
    plans = []
    for key, rows in by_key.items():
        choices = {r['model'] for r in rows}
        if len(choices) != 1:
            report['rejected'].append({'designator': key, 'reason': 'multiple_body_claims'})
            continue
        row = min(rows, key=lambda r: r['cost'])
        rivals = [r for r in by_body[row['model']] if r['key'] != key]
        if rivals and min(r['cost'] for r in rivals)-row['cost'] < 6:
            continue
        plans.append(row)
    if len(plans) > 32:
        report['rejected'].append({'reason': 'recovery_budget'})
        return result, report
    for row in plans:
        model = available[tuple(bodies[row['model']])]
        box = model['body_bbox']
        contacts = [c['point'] for c in model['contacts']]
        # Match the existing detector convention, not source-CAD pin numbering.
        if model['orientation'] == 'v':
            contacts.reverse()
        item = dict(designator=row['key'], type='r', bbox=list(box), output_bbox=list(box),
                    centre=[(box[i]+box[i+2])/2 for i in (0, 1)], orientation=model['orientation'],
                    text_anchor=copy.deepcopy(row['text']), score=float(row['text']['score']),
                    name=None, value=None, visible_passive_pins=True,
                    pins=[{'number': str(i+1), 'name': str(i+1), 'point': point} for i, point in enumerate(contacts)],
                    small_owned_resistor_evidence=copy.deepcopy(model))
        result.append(item)
        report['added'].append({'designator': row['key'], 'body_bbox': box,
                                'contacts': contacts, 'text_anchor': row['text']})
    return result, report
