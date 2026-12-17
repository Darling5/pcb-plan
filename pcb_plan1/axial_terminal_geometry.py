"""Joint refinement of existing diode terminals and their symbol-side strokes."""
import copy
import math
from collections import Counter

from .axial_symbol_evidence import measure_axial_symbol, subtract_measured_body
from .edarace_bridge import parse_hypergraph
from .topology import project, segment_hits


def refine_axial_terminals(output, rgb, origin, *, junctions=None, max_changes=8):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Axial terminal budget must be an integer in [0,32]')
    if origin != len(rgb) or junctions is None or not max_changes:
        return result, report
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    owners = {}
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners.setdefault(ref, set()).add(nid)
    pins = {(cid, key): [pin['point']['x'], origin-pin['point']['y']]
            for cid, group in output['pins'].items() for key, pin in group.items()}
    plans = []
    for cid, component in output['components'].items():
        group = output['pins'].get(cid, {})
        if component['type'] != 'd' or len(group) != 2:
            continue
        model = measure_axial_symbol(rgb, boxes[cid])
        if model is None:
            continue
        axis, body, raw = model['axis'], model['measured_body_bbox'], model['red_bbox']
        ordered = sorted(group, key=lambda key: pins[cid, key][axis])
        points = [pins[cid, key] for key in ordered]
        if (points[0][axis] >= body[axis] or points[1][axis] <= body[axis+2] or
                any(not raw[axis]-1 <= point[axis] <= raw[axis+2]+1 or
                    abs(point[1-axis]-model['green_contacts'][0][1-axis]) > 2 for point in points)):
            continue
        nids = [owners.get(cid+'.'+key.removeprefix('pin_'), set()) for key in ordered]
        if any(len(nid) != 1 for nid in nids) or nids[0] == nids[1]:
            continue
        if any(owner != cid and min(raw[2], box[2]) > max(raw[0], box[0]) and
               min(raw[3], box[3]) > max(raw[1], box[1]) for owner, box in boxes.items()):
            continue
        if any(owner != cid and project(point, model['green_contacts'])[0] <= 3 and
               raw[axis]-2 <= point[axis] <= raw[axis+2]+2
               for (owner, _), point in pins.items()):
            continue
        protected = False
        for node in junctions:
            q = node['point']
            if isinstance(q, dict):
                q = [q['x'], q['y']]
            if project(q, model['green_contacts'])[0] <= 2 and (
                    node.get('connected') is not True or min(math.dist(q, p) for p in model['green_contacts']) > 2):
                protected = True
        own_nets = nids[0] | nids[1]
        for nid, net in output['nets'].items():
            if nid in own_nets:
                continue
            if any(segment_hits([[p['x'], origin-p['y']] for p in edge], model['green_contacts'])
                   for edge in net['edges'].values()):
                protected = True
        if protected:
            continue
        clipping = copy.deepcopy(model)
        clipping['measured_body_bbox'][axis] = model['green_contacts'][0][axis]
        clipping['measured_body_bbox'][axis+2] = model['green_contacts'][1][axis]
        edits = []
        safe = True
        for key, targets, contact in zip(ordered, nids, model['green_contacts']):
            nid = next(iter(targets))
            remaining = []
            for eid, edge in output['nets'][nid]['edges'].items():
                segment = [[q['x'], origin-q['y']] for q in edge]
                pieces = subtract_measured_body(segment, clipping)
                if len(pieces) > 1:
                    safe = False
                    break
                if pieces:
                    remaining.append(pieces[0])
                if pieces != [segment]:
                    edits.append({'net': nid, 'edge': eid, 'before': segment, 'pieces': pieces})
            if not any(min(math.dist(contact, q) for q in segment) <= 2 for segment in remaining):
                safe = False
        if safe and edits:
            plans.append({'component': cid, 'model': model, 'pin_keys': ordered, 'edits': edits})
    claims = Counter((edit['net'], edit['edge']) for plan in plans for edit in plan['edits'])
    bodies = Counter(tuple(plan['model']['red_bbox']) for plan in plans)
    if len(plans) > max_changes:
        report['rejected'].append({'reason': 'axial_terminal_budget'})
        return result, report
    for plan in plans:
        if bodies[tuple(plan['model']['red_bbox'])] != 1 or any(claims[e['net'], e['edge']] != 1 for e in plan['edits']):
            continue
        for key, point in zip(plan['pin_keys'], plan['model']['green_contacts']):
            result['pins'][plan['component']][key]['point'] = {'x': float(point[0]), 'y': float(origin-point[1])}
        for edit in plan['edits']:
            if not edit['pieces']:
                del result['nets'][edit['net']]['edges'][edit['edge']]
            else:
                result['nets'][edit['net']]['edges'][edit['edge']] = [
                    {'x': float(q[0]), 'y': float(origin-q[1])} for q in edit['pieces'][0]]
        report['changes'].append(plan)
    return result, report
