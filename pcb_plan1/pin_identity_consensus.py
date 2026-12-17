"""Experimental endpoint-local identity review; not enabled by the pipeline."""
import copy
import math
from collections import Counter


def review_identity(primary, first, second, tolerance=2.0):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid identity tolerance')
    result = copy.deepcopy(primary)
    occupied = Counter(p['number'] for p in primary)
    counts = [Counter(p['number'] for p in view) for view in (first, second)]
    proposals = []
    for index, old in enumerate(primary):
        if sum(math.dist(old['point'], p['point']) <= tolerance for p in primary) != 1:
            continue
        nearby = [[p for p in view if math.dist(old['point'], p['point']) <= tolerance]
                  for view in (first, second)]
        if any(len(view) != 1 for view in nearby):
            continue
        a, b = (view[0] for view in nearby)
        token = a['number']
        if (token == old['number'] or token != b['number'] or
                a['name'] != old['name'] or b['name'] != old['name'] or
                math.dist(a['point'], b['point']) > tolerance or
                occupied[token] or any(count[token] != 1 for count in counts)):
            continue
        proposals.append((index, token))
    proposed_counts = Counter(token for _, token in proposals)
    changes = []
    for index, token in proposals:
        if proposed_counts[token] != 1:
            continue
        old = primary[index]
        result[index]['number'] = token
        changes.append(dict(before=old['number'], after=token, name=old['name'],
                            point=copy.deepcopy(old['point'])))
    return result, dict(changes=changes, views_are_not_independent=True)
