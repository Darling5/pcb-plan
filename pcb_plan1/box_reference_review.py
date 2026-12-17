"""Experimental pixel-backed exterior references for supported red symbol bodies."""
from collections import Counter
import copy
import math
import re

import cv2

from .power import _red_mask
from .segment import _rectangle_red_coverage, find_rectangles, split_wires


def reference_key(token, *, allow_unit_suffix=False):
    token = token.strip() if isinstance(token, str) else ''
    pattern = r'U[0-9]+[A-Z]?' if allow_unit_suffix else r'U[0-9]+'
    return token.upper() if re.fullmatch(pattern, token, re.IGNORECASE) else None


def header_bounds(shape, box):
    a, b, c, _ = box
    return [max(0, math.floor(a)-16), max(0, math.floor(b)-64),
            min(shape[1], math.ceil(c)+16), min(shape[0], math.floor(b))]


def candidates(rgb, rectangles):
    red = _red_mask(rgb)
    seen, result = set(), []
    for box in rectangles:
        key = tuple(box)
        if key in seen:
            continue
        seen.add(key)
        a, b, c, d = box
        if not (0 <= a < c < rgb.shape[1] and 0 <= b < d < rgb.shape[0]):
            continue
        coverage = _rectangle_red_coverage(red, box)
        if coverage < .95:
            continue
        bounds = header_bounds(rgb.shape, box)
        if bounds[3]-bounds[1] < 8:
            continue
        result.append(dict(bbox=list(box), header_bbox=bounds, red_edge_coverage=coverage))
    return result


def owners(text, proposals):
    a, b, c, d = text['bbox']
    result = []
    for index, proposal in enumerate(proposals):
        x1, _, x2, _ = proposal['bbox']
        left, top, right, bottom = proposal['header_bbox']
        if (x1 <= (a+c)/2 <= x2 and left+1 < a < c < right-1 and
                top+1 < b < d < bottom-1):
            result.append(index)
    return result


def triangle_candidates(rgb):
    from .triangle_enclosures import find_triangle_enclosures, measure_triangle_model
    proposals = []
    for enclosure in find_triangle_enclosures(rgb):
        model = measure_triangle_model(rgb, enclosure)
        if model is None:
            continue
        box = model['outline_bbox']
        bounds = header_bounds(rgb.shape, box)
        context = max(16, math.ceil((box[2]-box[0])/2))
        bounds[0] = max(0, math.floor(box[0])-context)
        bounds[2] = min(rgb.shape[1], math.ceil(box[2])+context)
        if bounds[3]-bounds[1] < 8:
            continue
        proposals.append(dict(bbox=list(box), header_bbox=bounds,
                              allow_unit_suffix=True, triangle_model=model))
    return proposals


def resolve_views(proposals, views):
    if len(views) != 2*len(proposals):
        raise ValueError('Reference review view count mismatch')
    reviewed = []
    for index, proposal in enumerate(proposals):
        pairs = views[2*index:2*index+2]
        key = lambda token: reference_key(token, allow_unit_suffix=proposal.get('allow_unit_suffix', False))
        eligible = [[t for t in view if key(t.get('text')) is not None
                     and t.get('score', 0) >= .9 and owners(t, proposals) == [index]] for view in pairs]
        reference = None
        anchor = None
        if all(len(view) == 1 for view in eligible):
            first, second = [view[0] for view in eligible]
            center = lambda box: [(box[0]+box[2])/2, (box[1]+box[3])/2]
            if (key(first['text']) == key(second['text']) and
                    math.dist(center(first['bbox']), center(second['bbox'])) <= 3):
                reference = key(first['text'])
                anchor = dict(first, text=reference, raw_text=first['text'])
        reviewed.append(dict(proposal, reference=reference, text_anchor=anchor, views=pairs))
    claims = Counter(row['reference'] for row in reviewed if row['reference'] is not None)
    for row in reviewed:
        if row['reference'] is not None and claims[row['reference']] != 1:
            row['conflicting_reference'] = row['reference']
            row['reference'] = None
            row['text_anchor'] = None
    return dict(proposals=reviewed, conflicting_references=sorted(ref for ref, count in claims.items() if count > 1),
                source_reference_used=False, prediction_modified=False,
                normal_entry=False, ready_for_submission=False)


def read_references(rgb, rectangles, recognize, max_candidates=32, recognize_words=None,
                    include_triangles=False):
    proposals = candidates(rgb, rectangles)
    triangle_budget_withheld = 0
    if include_triangles:
        triangles = triangle_candidates(rgb)
        if len(proposals)+len(triangles) <= max_candidates:
            proposals.extend(triangles)
        else:
            triangle_budget_withheld = len(triangles)
    if len(proposals) > max_candidates:
        raise ValueError('Reference review candidate budget exceeded')
    jobs = []
    for proposal in proposals:
        a, b, c, d = proposal['header_bbox']
        patch = cv2.copyMakeBorder(rgb[b:d, a:c], 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
    readings = recognize(jobs) if jobs else []
    if len(readings) != len(jobs):
        raise ValueError('Reference recognition result count mismatch')
    views = []
    for index, texts in enumerate(readings):
        a, b, _, _ = proposals[index//2]['header_bbox']
        views.append([dict(t, bbox=[t['bbox'][0]/3-4+a, t['bbox'][1]/3-4+b,
                                   t['bbox'][2]/3-4+a, t['bbox'][3]/3-4+b]) for t in texts])
    report = resolve_views(proposals, views)
    report['triangle_budget_withheld'] = triangle_budget_withheld
    report['recognition_views'] = len(jobs)
    report['isolated_word_reviews'] = []
    if recognize_words is not None:
        fallback_jobs, targets = [], []
        for index, row in enumerate(report['proposals']):
            if row['reference'] is not None or row.get('conflicting_reference'):
                continue
            regions = []
            for view in row['views']:
                for text in view:
                    a, b, c, d = text['bbox']
                    if not (d > b and .5 <= (c-a)/(d-b) <= 4 and owners(text, proposals) == [index]):
                        continue
                    center = [(a+c)/2, (b+d)/2]
                    if not any(math.dist(center, [(p[0]+p[2])/2, (p[1]+p[3])/2]) <= 3 for p in regions):
                        regions.append([a, b, c, d])
            if len(regions) != 1:
                continue
            a, b, c, d = regions[0]
            left, top = max(0, math.floor(a)-2), max(0, math.floor(b)-2)
            right, bottom = min(rgb.shape[1], math.ceil(c)+2), min(rgb.shape[0], math.ceil(d)+2)
            patch = cv2.copyMakeBorder(rgb[top:bottom, left:right], 4, 4, 4, 4,
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
                fallback_jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
            targets.append((index, regions[0]))
        words = recognize_words(fallback_jobs) if fallback_jobs else []
        if len(words) != len(fallback_jobs):
            raise ValueError('Isolated reference result count mismatch')
        for position, (index, bounds) in enumerate(targets):
            pair = words[2*position:2*position+2]
            unit = report['proposals'][index].get('allow_unit_suffix', False)
            key = reference_key(pair[0].get('text'), allow_unit_suffix=unit)
            accepted = (key is not None and key not in report['conflicting_references'] and
                        key == reference_key(pair[1].get('text'), allow_unit_suffix=unit) and
                        min(word.get('score', 0) for word in pair) >= .95)
            report['isolated_word_reviews'].append(dict(candidate=index, bbox=bounds, readings=pair,
                                                        accepted=accepted))
            if accepted:
                row = report['proposals'][index]
                row['reference'] = key
                row['text_anchor'] = dict(text=key, bbox=bounds,
                    score=min(word['score'] for word in pair), source='isolated_reference_review')
        claims = Counter(row['reference'] for row in report['proposals'] if row['reference'])
        for row in report['proposals']:
            if row['reference'] and claims[row['reference']] != 1:
                row['conflicting_reference'] = row['reference']
                row['reference'] = None
                row['text_anchor'] = None
        report['conflicting_references'] = sorted(set(report['conflicting_references']) |
                                                  {key for key, count in claims.items() if count > 1})
        report['recognition_views'] += len(fallback_jobs)
    report['limitation'] = ('U-number references above complete red rectangles or explicitly enabled '
        'measured two-terminal triangles; unit suffixes only on triangles. No model or pin inference. '
        'Shared OCR engine across views; not a correctness certificate or detector acceptance.')
    return report


def apply_references(detections, report):
    result = copy.deepcopy(detections)
    changes, rejected = [], []
    same_box = lambda a, b: max(abs(x-y) for x, y in zip(a, b)) <= 2
    for proposal in report['proposals']:
        reference = proposal['reference']
        if not reference:
            continue
        existing = [item for item in result if item.get('designator') == reference]
        matching = [item for item in existing if item['type'] == 'box' and
                    same_box(item['bbox'], proposal['bbox'])]
        foreign = [item for item in result if item.get('designator') != reference and
                   item['type'] == 'box' and same_box(item['bbox'], proposal['bbox'])]
        if foreign or len(matching) > 1 or any(item['type'] != 'box' for item in existing):
            rejected.append(dict(reference=reference, reason='ambiguous_existing_identity'))
            continue
        if any(item.get('pins') for item in existing if item not in matching):
            rejected.append(dict(reference=reference, reason='existing_pin_group_outside_reviewed_body'))
            continue
        if matching:
            if len(existing) == 1:
                continue
            selected = matching[0]
            result = [item for item in result if item.get('designator') != reference or item is selected]
            changes.append(dict(reference=reference, action='retain_unique_supported_duplicate'))
            continue
        box = proposal['bbox']
        anchor = proposal['text_anchor']
        entry = dict(designator=reference, type='box', bbox=list(box),
                     centre=[(box[0]+box[2])/2, (box[1]+box[3])/2], orientation='box',
                     text_anchor=copy.deepcopy(anchor), score=anchor['score'],
                     name=None, value=None, pins=[], reference_evidence='local_body_two_view')
        result = [item for item in result if item.get('designator') != reference]+[entry]
        changes.append(dict(reference=reference, action='replace_unpinned_body' if existing else 'add_visible_reference'))
    return result, dict(changes=changes, rejected=rejected)


def recover_references(detections, rgb, recognize, recognize_words, *, min_side=40,
                        max_wire_thickness=8, include_triangles=False,
                        reconcile_ownership=False, context_texts=(), known_models=()):
    red = _red_mask(rgb)
    rectangles = find_rectangles(split_wires(red.astype('uint8'), int(min_side), max_wire_thickness)['segments'],
                                 min_side)
    report = read_references(rgb, rectangles, recognize, recognize_words=recognize_words,
                             include_triangles=include_triangles)
    if reconcile_ownership:
        from .body_reference_ownership import fuse_context, reconcile_bodies
        report = fuse_context(report, context_texts)
        detections, report['body_ownership'] = reconcile_bodies(detections, report, rgb)
    result, decisions = apply_references(detections, report)
    report.update(decisions)
    report['models_changed'] = []
    changed = {row['reference'] for row in decisions['changes']}
    if reconcile_ownership:
        changed.update(row['after'] for row in report['body_ownership']['rebound'])
    if include_triangles or reconcile_ownership:
        from .ic_model_review import agreed_model
        for proposal in report['proposals']:
            ref = proposal['reference']
            if ((not proposal.get('triangle_model') and not reconcile_ownership) or
                    ref not in changed):
                continue
            items = [item for item in result if item.get('designator') == ref]
            if len(items) != 1 or items[0].get('name') is not None:
                continue
            item = items[0]
            a, b, c, d = proposal['header_bbox']
            complete = [[t for t in view if a+1 < t['bbox'][0] < t['bbox'][2] < c-1
                         and b+1 < t['bbox'][1] < t['bbox'][3] < d-1]
                        for view in proposal['views']]
            model = agreed_model(complete, item, result, known_models)
            if model is not None:
                item['name'] = model
                report['models_changed'].append(dict(reference=ref, model=model,
                    evidence='two_view_exterior_model'))
    return result, report
