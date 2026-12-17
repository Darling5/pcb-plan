"""Pixel-backed, simultaneous body/reference ownership before pin inference."""
from collections import Counter, defaultdict
import copy
import math

from .box_reference_review import owners, reference_key
from .power import _red_mask
from .segment import _rectangle_red_coverage


def fuse_context(report, texts):
    result = copy.deepcopy(report)
    proposals = result['proposals']
    reviews = []
    center = lambda text: [(text['bbox'][i]+text['bbox'][i+2])/2 for i in (0, 1)]
    for index, row in enumerate(proposals):
        if row.get('reference') or row.get('conflicting_reference') or row.get('triangle_model'):
            continue
        def eligible(view):
            return [t for t in view if reference_key(t.get('text')) is not None
                    and isinstance(t.get('score'), (float, int)) and not isinstance(t['score'], bool)
                    and math.isfinite(t['score']) and .9 <= t['score'] <= 1
                    and owners(t, proposals) == [index]]
        local = [eligible(view) for view in row['views']]
        context = eligible(texts)
        if len(context) != 1 or not any(local) or any(len(view) > 1 for view in local):
            continue
        readings = [t for view in local for t in view]+context
        refs = {reference_key(t['text']) for t in readings}
        if len(refs) != 1 or any(math.dist(center(a), center(b)) > 3 for a in readings for b in readings):
            continue
        ref = refs.pop()
        row['reference'] = ref
        row['text_anchor'] = dict(context[0], text=ref, raw_text=context[0]['text'])
        reviews.append(dict(reference=ref, bbox=row['bbox'], evidence='full_page_and_local_literal_agreement'))
    claims = Counter(row['reference'] for row in proposals if row.get('reference'))
    conflicts = {ref for ref, count in claims.items() if count > 1}
    for row in proposals:
        if row.get('reference') in conflicts:
            row['conflicting_reference'] = row['reference']
            row['reference'], row['text_anchor'] = None, None
    result['conflicting_references'] = sorted(set(result['conflicting_references']) | conflicts)
    result['context_reference_reviews'] = reviews
    return result


def reconcile_bodies(detections, report, rgb):
    result = copy.deepcopy(detections)
    decisions = dict(rebound=[], unresolved=[], dropped=[], rejected=[])
    red = _red_mask(rgb)
    same_box = lambda a, b: max(abs(x-y) for x, y in zip(a, b)) <= 2
    candidates = [p for p in report['proposals'] if p.get('reference') and
                  reference_key(p['reference']) == p['reference'] and
                  not p.get('triangle_model') and p.get('red_edge_coverage', 0) >= .95
                  and _rectangle_red_coverage(red, p['bbox']) >= .95]
    counts = Counter(p['reference'] for p in candidates)
    plans = []
    for proposal in candidates:
        ref = proposal['reference']
        existing = [d for d in detections if d.get('designator') == ref]
        matches = [i for i, d in enumerate(detections)
                   if d['type'] == 'box' and same_box(d['bbox'], proposal['bbox'])]
        if counts[ref] != 1 or len(matches) > 1 or any(d['type'] != 'box' for d in existing):
            decisions['rejected'].append(dict(reference=ref, reason='ambiguous_identity_or_body'))
            continue
        plans.append((proposal, matches[0] if matches else None))
    claims = defaultdict(list)
    for proposal, index in plans:
        if index is not None:
            claims[index].append(proposal['reference'])
    ambiguous = {i for i, refs in claims.items() if len(refs) != 1}
    decisions['rejected'].extend(dict(references=claims[i], reason='competing_reference_claims')
                                 for i in sorted(ambiguous))
    plans = [(p, i) for p, i in plans if i not in ambiguous]
    active = {p['reference'] for p, _ in plans}
    selected = {i: p for p, i in plans if i is not None}
    reserved = {d.get('designator') for d in detections}
    dropped = set()
    for index, item in enumerate(result):
        old = item.get('designator')
        if index in selected:
            row = selected[index]
            if old != row['reference']:
                item['designator'] = row['reference']
                item['text_anchor'] = copy.deepcopy(row['text_anchor'])
                item['reference_evidence'] = 'local_body_reference_ownership'
                decisions['rebound'].append(dict(before=old, after=item['designator'],
                    bbox=list(map(float, item['bbox'])), pin_count=len(item.get('pins', []))))
        elif old in active:
            if not item.get('pins') and _rectangle_red_coverage(red, item['bbox']) < .95:
                dropped.add(index)
                decisions['dropped'].append(dict(reference=old, bbox=list(map(float, item['bbox'])),
                                                 reason='unconfirmed_unpinned_region'))
                continue
            suffix = index
            anonymous = 'UNRESOLVED_BODY_'+str(suffix).zfill(4)
            while anonymous in reserved:
                suffix += 1
                anonymous = 'UNRESOLVED_BODY_'+str(suffix).zfill(4)
            reserved.add(anonymous)
            item['designator'] = anonymous
            item.pop('text_anchor', None)
            item['reference_evidence'] = 'unresolved_after_body_reference_review'
            decisions['unresolved'].append(dict(before=old, after=anonymous,
                bbox=list(map(float, item['bbox'])), pin_count=len(item.get('pins', []))))
    return [item for i, item in enumerate(result) if i not in dropped], decisions
