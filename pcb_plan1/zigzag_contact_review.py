"""Bind measured zigzag terminals to existing raw-green wire owners atomically."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits
from .zigzag_resistor_geometry import zigzag_resistor_models
from .green_contact_owner import direct_green_wire_owner


def refine_zigzag_contacts(output, rgb, origin, *, junctions=None, max_changes=8):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Zigzag contact budget must be an integer in [0,32]')
    if junctions is None or origin != rgb.shape[0] or max_changes == 0:
        return result, report
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]] for cid, c in components.items()}
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    members = {nid: parse_hypergraph(net['hyperGraph'], components) for nid, net in output['nets'].items()}
    owners = defaultdict(list)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    target_edges = [e for e in edges if members[e[0]]]
    nodes = [list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']] for j in junctions]
    pixels = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
    _, labels = cv2.connectedComponents(green.astype(np.uint8), connectivity=8)
    models = zigzag_resistor_models(rgb)
    choices = {}
    for cid, c in components.items():
        if c['type'] != 'r' or len(output['pins'].get(cid, {})) != 2:
            continue
        a, b, c, d = boxes[cid]
        centre = [(a+c)/2, (b+d)/2]
        choices[cid] = [i for i, m in enumerate(models) if m['core_bbox'][0] <= centre[0] <= m['core_bbox'][2] and m['core_bbox'][1] <= centre[1] <= m['core_bbox'][3]]
    claims = Counter(i for values in choices.values() for i in values)
    plans, rejected = [], Counter()
    for cid, indices in choices.items():
        if len(indices) != 1 or claims[indices[0]] != 1:
            continue
        model = models[indices[0]]
        a, b, c, d = model['bbox']
        if (any(key != cid and min(c, box[2]) > max(a, box[0]) and min(d, box[3]) > max(b, box[1]) for key, box in boxes.items())
                or any(a-2 <= p[0] <= c+2 and b-2 <= p[1] <= d+2 for p in nodes)):
            rejected['competing_body_or_junction'] += 1
            continue
        axis = 0 if model['orientation'] == 'h' else 1
        cross = 1-axis
        refs = sorted([cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]], key=lambda r: points[r][axis])
        middle = (model['core_bbox'][axis]+model['core_bbox'][axis+2])/2
        across = sum(p[cross] for p in model['contacts'])/2
        if (not points[refs[0]][axis] < middle < points[refs[1]][axis]
                or any(len(owners[r]) != 1 or abs(points[r][cross]-across) > 3 for r in refs)
                or any(not a-2 <= points[r][0] <= c+2 or not b-2 <= points[r][1] <= d+2 for r in refs)):
            rejected['ambiguous_pin_sides_or_ownership'] += 1
            continue
        contacts = model['contacts']
        if all(math.dist(points[r], p) <= .5 for r, p in zip(refs, contacts)):
            continue
        if any(r not in refs and (a-2 <= p[0] <= c+2 and b-2 <= p[1] <= d+2 or any(math.dist(p, q) <= 2 for q in contacts)) for r, p in points.items()):
            rejected['competing_pin'] += 1
            continue
        targets = [direct_green_wire_owner(p, target_edges, green, labels) for p in contacts]
        if any(t is None for t in targets) or targets[0]['net'] == targets[1]['net']:
            rejected['no_unique_distinct_green_owners'] += 1
            continue
        moves, joins, updates = [], [], []
        valid = True
        for side, (ref, point, target) in enumerate(zip(refs, contacts, targets)):
            source, nid = owners[ref][0], target['net']
            if source != nid:
                if members[source] != [ref] or output['nets'][source]['edges']:
                    valid = False
                    break
                joins.append(dict(pin=ref, source_net=source, target_net=nid))
            moves.append(dict(pin=ref, key='pin_'+ref.removeprefix(cid+'.'), before=points[ref], after=point))
            direction = -1 if side == 0 else 1
            wall = model['core_bbox'][axis if side == 0 else axis+2]
            for onid, eid, line in edges:
                for end, old in enumerate(line):
                    if not (a <= old[0] < c and b <= old[1] < d):
                        continue
                    if onid != nid or abs(old[cross]-point[cross]) > 2:
                        continue
                    other = line[1-end]
                    if not (-1 <= (old[axis]-wall)*direction <= (point[axis]-wall)*direction
                            and (other[axis]-point[axis])*direction >= 8 and abs(other[cross]-point[cross]) <= 2):
                        continue
                    removed = [old, point]
                    support = colour_support(red, green, removed)
                    if (support['red_support'] is None or support['red_support'] < .75
                            or not raw_colour_connected(ink, np.zeros_like(ink), removed)):
                        continue
                    if any((qnid, qeid) != (onid, eid) and
                           (any(math.dist(p, point) > 2 for p in segment_hits(removed, edge))
                            or any(project(p, removed)[0] <= 2 and math.dist(p, point) > 2 for p in edge)) for qnid, qeid, edge in edges):
                        valid = False
                        break
                    updates.append(dict(net=onid, edge=eid, end=end, before=old, after=point))
        if not valid:
            rejected['non_singleton_reassignment_or_branch'] += 1
            continue
        updated = {(u['net'], u['edge']) for u in updates}
        ca, cb, cc, cd = model['core_bbox']
        boundary = [[[ca, cb], [cc, cb]], [[cc, cb], [cc, cd]], [[cc, cd], [ca, cd]], [[ca, cd], [ca, cb]]]
        if any((nid, eid) not in updated and (any(a <= p[0] < c and b <= p[1] < d for p in line)
                   or any(segment_hits(line, side) for side in boundary)) for nid, eid, line in edges):
            rejected['unresolved_wire_inside_symbol'] += 1
            continue
        plans.append(dict(component=cid, points=moves, joins=joins, wire_updates=updates, evidence=model, targets=targets))
    if len(plans) > max_changes:
        report['rejected'] = {'budget_exceeded': len(plans)}
        return result, report
    edge_claims = Counter((u['net'], u['edge'], u['end']) for p in plans for u in p['wire_updates'])
    for plan in plans:
        if any(edge_claims[(u['net'], u['edge'], u['end'])] != 1 for u in plan['wire_updates']):
            rejected['competing_wire_updates'] += 1
            continue
        for move in plan['points']:
            result['pins'][plan['component']][move['key']]['point'] = {'x': move['after'][0], 'y': origin-move['after'][1]}
        for update in plan['wire_updates']:
            result['nets'][update['net']]['edges'][update['edge']][update['end']] = {'x': update['after'][0], 'y': origin-update['after'][1]}
        for join in plan['joins']:
            net = result['nets'][join['target_net']]
            net['hyperGraph'] = '('+','.join([*parse_hypergraph(net['hyperGraph'], components), join['pin']])+')'
            del result['nets'][join['source_net']]
        report['changes'].append(plan)
    report['rejected'] = dict(rejected)
    return result, report
