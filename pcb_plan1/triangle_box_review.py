"""Review unpinned box bounds; never invent unit aliases, pins or net edits."""
import copy
import math
from collections import Counter

import numpy as np

from .owned_capacitor_recovery import label_views
from .oriented_pin_review import rotate_box
from .power import _red_mask
from .same_side_resistor_values import _agreed, _scaled
from .symbol_ownership import enclosure_evidence
from .triangle_enclosures import find_triangle_enclosures, measure_triangle_model


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def exclusive_geometry_plans(plans, boxes, pins):
    valid = {p['component']: p for p in plans}
    for _ in range(len(valid)+1):
        rejected = set()
        for cid, plan in valid.items():
            box = plan['model']['outline_bbox']
            for other, old_box in boxes.items():
                if other == cid:
                    continue
                effective = valid[other]['model']['outline_bbox'] if other in valid else old_box
                if overlaps(box, effective):
                    rejected.add(cid)
            if any(owner != cid and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
                   for owner, p in pins):
                rejected.add(cid)
        if not rejected:
            break
        valid = {cid: p for cid, p in valid.items() if cid not in rejected}
    return list(valid.values())


def frame_support(red, box):
    a, b, c, d = box
    values = []
    for start, stop in (((a, b), (c, b)), ((c, b), (c, d)), ((c, d), (a, d)), ((a, d), (a, b))):
        hits = []
        for x, y in np.linspace(start, stop, math.ceil(math.dist(start, stop))+1):
            x, y = round(x), round(y)
            if not 1 <= x < red.shape[1]-1 or not 1 <= y < red.shape[0]-1:
                return None
            hits.append(bool(red[y-1:y+2, x-1:x+2].any()))
        values.append(sum(hits)/len(hits))
    return values


def refine_triangle_component_boxes(output, rgb, origin, *, detections, reader, max_changes=8):
    result = copy.deepcopy(output)
    report = {'updates': [], 'rejected': [], 'warnings': [], 'views': 0}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 16:
        raise ValueError('Triangle box review budget must be an integer in [0,16]')
    if origin != rgb.shape[0] or not max_changes or not callable(reader):
        return result, report
    models = [m for row in find_triangle_enclosures(rgb) if (m := measure_triangle_model(rgb, row)) is not None]
    if not models:
        return result, report
    red = _red_mask(rgb)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    anchors = {d['designator']: d.get('text_anchor') for d in detections}
    counts = Counter(d['designator'] for d in detections)
    candidates = []
    for cid, c in output['components'].items():
        anchor = anchors.get(cid)
        if (c['type'] != 'box' or output['pins'].get(cid) or counts[cid] != 1 or not anchor
                or anchor.get('text', '').strip() != cid):
            continue
        support = frame_support(red, boxes[cid])
        if support is None or sum(s < .2 for s in support) < 2:
            continue
        b = anchor['bbox']
        view = label_views(rgb, [math.floor(b[0])-2, math.floor(b[1])-2, math.ceil(b[2])+2, math.ceil(b[3])+2])
        if view is not None:
            candidates.append(dict(component=cid, before=boxes[cid], frame_support=support, view=view))
    if not candidates:
        return result, report
    if len(candidates) > max_changes:
        report['warnings'].append({'type': 'triangle_reference_budget'})
        return result, report
    images = [_scaled(image, turn) for p in candidates for turn in range(4) for image in p['view']['images']]
    try:
        readings = reader(images)
        report['views'] = len(images)
        if not isinstance(readings, list) or len(readings) != len(images):
            raise ValueError('Triangle reference batch length mismatch')
        plans = []
        for i, plan in enumerate(candidates):
            turns = [turn for turn in range(4) if _agreed(readings[i*8+2*turn:i*8+2*turn+2], .98) == plan['component']]
            if len(turns) == 1:
                turn = turns[0]
                b = rotate_box(plan['view']['glyph_bounds'], rgb.shape[1], rgb.shape[0], turn)
                choices = []
                for model in models:
                    q = rotate_box(model['outline_bbox'], rgb.shape[1], rgb.shape[0], turn)
                    if (q[0] <= (b[0]+b[2])/2 <= q[2] and b[3] <= q[1] and
                            q[1]-b[3] <= min(80, max(40, 3*min(b[2]-b[0], b[3]-b[1])))):
                        choices.append(model)
                if len(choices) != 1:
                    report['rejected'].append({'component': plan['component'], 'reason': 'ambiguous_reference_body'})
                elif enclosure_evidence(rgb, choices[0]['outline_bbox']):
                    report['rejected'].append({'component': plan['component'], 'reason': 'enclosing_symbol_unresolved'})
                else:
                    if max(abs(a-b) for a, b in zip(plan['before'], choices[0]['outline_bbox'])) <= .5:
                        continue
                    plans.append({**{k: v for k, v in plan.items() if k != 'view'},
                                  'model': choices[0], 'reference_rotation': turn})
            else:
                report['rejected'].append({'component': plan['component'], 'reason': 'unconfirmed_reference'})
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['warnings'].append({'type': 'triangle_reference_failed', 'error_type': type(error).__name__})
        return result, report
    uses = Counter(tuple(p['model']['outline_bbox']) for p in plans)
    plans = [p for p in plans if uses[tuple(p['model']['outline_bbox'])] == 1]
    pins = [(cid, [p['point']['x'], origin-p['point']['y']]) for cid, group in output['pins'].items() for p in group.values()]
    plans = exclusive_geometry_plans(plans, boxes, pins)
    for plan in plans:
        cid = plan['component']
        a, b, c, d = plan['model']['outline_bbox']
        result['components'][cid]['bbox'] = [a, origin-d, c, origin-b]
        report['updates'].append(plan)
    return result, report
