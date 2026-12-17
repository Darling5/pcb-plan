"""Atomically align an existing diode and its wires to complete physical leads."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .edarace_bridge import parse_hypergraph
from .hollow_led_geometry import hollow_led_body
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def _narrow_lead(red, body, contact, body_width):
    length = math.dist(body, contact)
    axis = 1 if body[0] == contact[0] else 0
    across = 1-axis
    direction = 1 if contact[axis] > body[axis] else -1
    first = None
    # The triangle contour's inner base precedes its thick outer stroke.
    # Only one contiguous root flare is allowed; later bulges are not leads.
    root_limit = max(2, math.ceil(.25*body_width))
    for step in range(1, math.ceil(length)):
        q = [round(v) for v in body]
        q[axis] += direction*step
        if not 4 <= q[0] < red.shape[1]-4 or not 4 <= q[1] < red.shape[0]-4:
            return False
        lo = q[across]-4
        profile = red[q[1], lo:lo+9] if axis == 1 else red[lo:lo+9, q[0]]
        hits = np.flatnonzero(profile)
        narrow = (1 <= len(hits) <= 5 and hits[0] > 0 and hits[-1] < 8
                  and not np.any(np.diff(hits) > 1) and abs(float(np.median(hits)+lo)-body[across]) <= 1.5)
        if not narrow:
            if first is not None or step > root_limit:
                return False
        elif first is None:
            first = step
    return first is not None and length-first >= 3


def refine_measured_diode_contacts(output, rgb, origin, *, junctions=None, max_changes=4):
    """Keep identity, polarity, boxes and net membership; require both lead proofs."""
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 16:
        raise ValueError('Measured diode budget must be an integer in [0,16]')
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if junctions is None or origin != rgb.shape[0] or max_changes == 0:
        return result, report
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in components.items()}
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], components):
            owners[ref].append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    nodes = [list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']]
             for j in junctions]
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
    blank = np.zeros_like(red)
    models = {}
    for cid, c in components.items():
        group = output['pins'].get(cid, {})
        if (c['type'] != 'd' or set(group) != {'pin_1', 'pin_2'}
                or group['pin_1'].get('pinname') != 'K' or group['pin_2'].get('pinname') != 'A'):
            continue
        a, b, c, d = boxes[cid]
        pad = 2*max(c-a, d-b)
        model = hollow_led_body(rgb, [max(0, a-pad), max(0, b-pad), min(rgb.shape[1], c+pad), min(rgb.shape[0], d+pad)],
                                owned_center=[(a+c)/2, (b+d)/2])
        if model is not None:
            models[cid] = model
    claims = Counter(tuple(model['body_bbox']) for model in models.values())
    rejected = Counter()
    plans = []
    for cid, model in models.items():
        if claims[tuple(model['body_bbox'])] != 1:
            rejected['competing_model_owner'] += 1
            continue
        a, b, c, d = model['body_bbox']
        if any(other != cid and min(c, box[2]) > max(a, box[0]) and min(d, box[3]) > max(b, box[1])
               for other, box in boxes.items()):
            rejected['competing_body_owner'] += 1
            continue
        refs = [cid+'.1', cid+'.2']
        if any(len(owners[ref]) != 1 for ref in refs) or owners[refs[0]] == owners[refs[1]]:
            rejected['ambiguous_terminal_nets'] += 1
            continue
        pin_updates, wire_updates = [], []
        reason = None
        for key, measured in model['pins'].items():
            ref = cid+'.'+key.removeprefix('pin_')
            old, contact, body = points[ref], measured['point'], measured['body_point']
            lead = [body, contact]
            distance, _, _ = project(old, lead)
            if distance > 2 or math.dist(*lead) < 6:
                reason = 'existing_pin_side_or_polarity_conflict'
                break
            length = math.dist(*lead)
            direction = [(contact[i]-body[i])/length for i in range(2)]
            inner = [contact[i]-2*direction[i] for i in range(2)]
            near = [contact[i]+4*direction[i] for i in range(2)]
            far = [contact[i]+8*direction[i] for i in range(2)]
            outlet = colour_support(blank, green, [near, far])
            cross = 0 if model['rotation'] % 2 == 0 else 1
            body_width = model['body_bbox'][cross+2]-model['body_bbox'][cross]
            if (not _narrow_lead(red, body, contact, body_width) or not raw_colour_connected(red, blank, [body, inner])
                    or not raw_colour_connected(ink, blank, [body, far])
                    or outlet['green_support'] is None or outlet['green_support'] < .8):
                reason = 'no_complete_lead_and_green_outlet'
                break
            if (any(other != ref and project(point, lead)[0] <= 2 for other, point in points.items())
                    or any(project(node, lead)[0] <= 2 for node in nodes)):
                reason = 'pin_or_node_on_lead'
                break
            lo = [min(p[i] for p in lead)-2 for i in range(2)]
            hi = [max(p[i] for p in lead)+2 for i in range(2)]
            if any(other != cid and min(box[2], hi[0]) >= max(box[0], lo[0])
                   and min(box[3], hi[1]) >= max(box[1], lo[1]) for other, box in boxes.items()):
                reason = 'other_body_on_lead'
                break
            if math.dist(old, contact) < 3:
                continue
            nid = owners[ref][0]
            candidates = []
            for onid, eid, line in edges:
                if onid != nid:
                    continue
                for end, endpoint in enumerate(line):
                    error, t, _ = project(endpoint, lead)
                    if math.dist(endpoint, old) > 2 or error > 2 or not 0 < t < 1:
                        continue
                    other = line[1-end]
                    cross = 0 if model['rotation'] % 2 == 0 else 1
                    if (abs(endpoint[cross]-other[cross]) > 1 or abs(contact[cross]-endpoint[cross]) > 2
                            or sum((other[i]-contact[i])*direction[i] for i in range(2)) < 8):
                        continue
                    candidates.append((eid, end, endpoint))
            if len(candidates) != 1:
                reason = 'no_unique_owned_wire_end'
                break
            eid, end, endpoint = candidates[0]
            removed = [endpoint, contact]
            if (any(other != ref and project(point, removed)[0] <= 2 for other, point in points.items())
                    or any(project(node, removed)[0] <= 2 for node in nodes)):
                reason = 'pin_or_node_on_removed_interval'
                break
            if any(segment_hits(removed, line) or any(project(point, removed)[0] <= 2 for point in line)
                   for onid, oeid, line in edges if (onid, oeid) != (nid, eid)):
                reason = 'branch_on_removed_interval'
                break
            pin_updates.append(dict(key=key, before=old, after=contact))
            wire_updates.append(dict(net=nid, edge=eid, end=end, before=endpoint, after=contact))
        if reason:
            rejected[reason] += 1
        elif pin_updates:
            plans.append(dict(component=cid, points=pin_updates, wire_updates=wire_updates, evidence=model))
    if len(plans) > max_changes:
        report['rejected'] = {'budget_exceeded': len(plans)}
        return result, report
    endpoint_claims = Counter((p['net'], p['edge'], p['end']) for plan in plans for p in plan['wire_updates'])
    for plan in plans:
        if any(endpoint_claims[(p['net'], p['edge'], p['end'])] != 1 for p in plan['wire_updates']):
            rejected['competing_wire_end_owner'] += 1
            continue
        for move in plan['points']:
            result['pins'][plan['component']][move['key']]['point'] = {'x': move['after'][0], 'y': origin-move['after'][1]}
        for move in plan['wire_updates']:
            result['nets'][move['net']]['edges'][move['edge']][move['end']] = {'x': move['after'][0], 'y': origin-move['after'][1]}
        report['changes'].append(plan)
    report['rejected'] = dict(rejected)
    return result, report
