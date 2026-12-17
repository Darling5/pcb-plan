"""Reconcile observed IC/connector units without inventing pins or connections.

Requires multiple letter-suffixed units, a shared nonempty model and disjoint
numbered terminals. A conflicting base identity or pin number rejects the group.
No image IDs, reference annotations or device-specific coordinate rules.
"""
import copy
import math
import re
from collections import defaultdict


def reconcile_units(document):
    groups = defaultdict(list)
    for cid, component in document['components'].items():
        match = re.fullmatch(r'((?:U|IC|J|CN|P)[0-9]+)([A-Z])', cid)
        if match and component.get('type') == 'box':
            groups[match[1]].append(cid)
    report = dict(merged=[], rejected=[], identity_map={})
    accepted = []
    for base, units in sorted(groups.items()):
        if len(units) < 2:
            continue
        reason = None
        if base in document['components'] or base in document['pins']:
            reason = 'base_identity_exists'
        models, numbers = set(), set()
        for cid in units:
            component = document['components'][cid]
            names = {component[k] for k in ('Name', 'name') if k in component}
            if len(names) != 1 or not all(isinstance(v, str) and v.strip() for v in names):
                reason = reason or 'ambiguous_model'
            else:
                models.update(names)
            box = component.get('bbox', [])
            if (len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                reason = reason or 'invalid_body'
            pins = document['pins'].get(cid, {})
            if not pins or any(not re.fullmatch(r'pin_[A-Za-z0-9]+', n) for n in pins):
                reason = reason or 'incomplete_number_evidence'
            if numbers.intersection(pins):
                reason = reason or 'pin_number_conflict'
            numbers.update(pins)
        if len(models) != 1:
            reason = reason or 'model_conflict'
        if reason:
            report['rejected'].append(dict(base=base, units=sorted(units), reason=reason))
        else:
            accepted.append((base, sorted(units)))
    if not accepted:
        return document, report
    result = copy.deepcopy(document)
    for base, units in accepted:
        component = copy.deepcopy(result['components'][units[0]])
        boxes = [result['components'][cid]['bbox'] for cid in units]
        component['bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                             max(b[2] for b in boxes), max(b[3] for b in boxes)]
        result['components'][base] = component
        result['pins'][base] = {}
        for cid in units:
            result['pins'][base].update(result['pins'].pop(cid))
            del result['components'][cid]
            report['identity_map'][cid] = base
        report['merged'].append(dict(base=base, units=units, model=component.get('Name', component.get('name')),
                                     pins=len(result['pins'][base])))
    # Only replace complete component tokens before a dot, never substrings.
    token = re.compile(r'(^|[(,]\s*)((?:U|IC|J|CN|P)[0-9]+[A-Z])(?=\.)')
    for net in result['nets'].values():
        net['hyperGraph'] = token.sub(lambda m: m[1]+report['identity_map'].get(m[2],m[2]),net['hyperGraph'])
    return result, report
