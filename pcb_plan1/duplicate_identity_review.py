"""Bounded pixel review of competing references, without changing their fields."""
from collections import defaultdict
import math

import cv2


def review_references(detections, rgb, read_views, max_candidates=32):
    groups = defaultdict(list)
    for index, item in enumerate(detections):
        if item.get('designator'):
            groups[item['designator']].append(index)
    report = dict(confirmed=[], unresolved=[], reviews=[], warnings=[], views=0)
    duplicate_groups = {ref: indices for ref, indices in groups.items() if len(indices) > 1}
    indices = [index for group in duplicate_groups.values() for index in group]
    if not indices:
        return list(detections), report
    if len(indices) > max_candidates or not callable(read_views):
        report['warnings'].append(dict(type='duplicate_reference_budget_or_reader'))
        return list(detections), report
    proposals, jobs = [], []
    for index in indices:
        item = detections[index]
        anchor = item.get('text_anchor') or {}
        box = anchor.get('bbox')
        if not box or anchor.get('text', '').strip().upper() != item['designator']:
            continue
        a, b, c, d = box
        if not (0 <= a < c <= rgb.shape[1] and 0 <= b < d <= rgb.shape[0]):
            continue
        padding = max(8, math.ceil(min(c-a, d-b)))
        bounds = [max(0, math.floor(a)-padding), max(0, math.floor(b)-padding),
                  min(rgb.shape[1], math.ceil(c)+padding), min(rgb.shape[0], math.ceil(d)+padding)]
        left, top, right, bottom = bounds
        patch = cv2.copyMakeBorder(rgb[top:bottom, left:right], 4, 4, 4, 4,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
        proposals.append(dict(index=index, reference=item['designator'], bounds=bounds,
                              anchor_bbox=list(map(float, box)), body_bbox=list(map(float, item['bbox']))))
    try:
        readings = read_views(jobs) if jobs else []
        if len(readings) != len(jobs):
            raise ValueError('Duplicate reference result count mismatch')
        confirmed = defaultdict(list)
        for position, proposal in enumerate(proposals):
            left, top, right, bottom = proposal['bounds']
            a, b, c, d = proposal['anchor_bbox']
            bx1, by1, bx2, by2 = proposal['body_bbox']
            eligible = []
            for view in readings[2*position:2*position+2]:
                matches = []
                for text in view:
                    score = text.get('score', 0)
                    if (text.get('text', '').strip().upper() != proposal['reference'] or
                            not isinstance(score, (int, float)) or isinstance(score, bool) or
                            not math.isfinite(score) or not .9 <= score <= 1):
                        continue
                    x1, y1, x2, y2 = text['bbox']
                    box = [x1/3-4+left, y1/3-4+top, x2/3-4+left, y2/3-4+top]
                    center = [(box[0]+box[2])/2, (box[1]+box[3])/2]
                    if (left+1 < box[0] < box[2] < right-1 and top+1 < box[1] < box[3] < bottom-1
                            and math.dist(center, [(a+c)/2, (b+d)/2]) <= max(4, (d-b)/2)
                            and not (bx1 <= center[0] <= bx2 and by1 <= center[1] <= by2)):
                        matches.append(dict(text=text['text'], bbox=box, score=float(score)))
                eligible.append(matches)
            report['reviews'].append(dict(reference=proposal['reference'], index=proposal['index'],
                bounds=proposal['bounds'], texts=[[t.get('text') for t in view]
                    for view in readings[2*position:2*position+2]],
                eligible_counts=[len(view) for view in eligible]))
            if all(len(view) == 1 for view in eligible):
                center = lambda t: [(t['bbox'][0]+t['bbox'][2])/2, (t['bbox'][1]+t['bbox'][3])/2]
                if math.dist(center(eligible[0][0]), center(eligible[1][0])) <= 3:
                    confirmed[proposal['reference']].append(dict(proposal, readings=eligible))
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['warnings'].append(dict(type='duplicate_reference_failed', error_type=type(error).__name__))
        return list(detections), report
    report['views'] = len(jobs)
    result = list(detections)
    for ref, group in duplicate_groups.items():
        candidates = confirmed.get(ref, [])
        if len(candidates) != 1:
            report['unresolved'].append(dict(reference=ref, confirmed_candidates=len(candidates)))
            continue
        row = candidates[0]
        first, chosen = group[0], row['index']
        result[first], result[chosen] = result[chosen], result[first]
        report['confirmed'].append(dict(row, original_first=first, preferred=chosen))
    return result, report
