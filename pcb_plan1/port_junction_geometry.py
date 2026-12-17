"""Measure an outlined port attached by red stem to an existing junction."""
import math
import copy
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .edarace_bridge import parse_hypergraph
from .topology import project


def measure_port_junction(rgb, box, point, junctions):
    red = _red_mask(rgb).astype(np.uint8)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    radii = cv2.distanceTransform(red, cv2.DIST_L2, 5)
    proposals = []
    for node in junctions:
        if node.get('connected') is not True:
            continue
        anchor = node['point']
        if isinstance(anchor, dict):
            anchor = [anchor['x'], anchor['y']]
        if math.dist(point, anchor) > 16:
            continue
        core = attached_junction_centre(red, green, anchor, radii=radii)
        if core is None or math.dist(core['point'], anchor) > 2:
            continue
        contact = core['point']
        if not 2 < math.dist(point, contact) <= core['core_radius']+2:
            continue
        x, y = map(round, contact)
        label = int(labels[y, x])
        if not label:
            continue
        component = (labels == label).astype(np.uint8)
        contours, hierarchy = cv2.findContours(component, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        holes = []
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] < 0:
                continue
            a, b, w, h = cv2.boundingRect(contour)
            if not (box[0]-8 <= a and box[1]-8 <= b and a+w <= box[2]+8 and b+h <= box[3]+8):
                continue
            polygon = cv2.approxPolyDP(contour, .04*cv2.arcLength(contour, True), True)
            if len(polygon) == 5 and cv2.isContourConvex(polygon) and min(w, h) >= 8:
                holes.append((contour, polygon, [a, b, a+w, b+h]))
        if len(holes) != 1:
            continue
        _, polygon, bounds = holes[0]
        centre = [(bounds[i]+bounds[i+2])/2 for i in (0, 1)]
        axis = max(range(2), key=lambda i: abs(centre[i]-contact[i]))
        cross = 1-axis
        if abs(point[cross]-contact[cross]) > 2 or not bounds[cross] <= contact[cross] <= bounds[cross+2]:
            continue
        sign = 1 if centre[axis] > contact[axis] else -1
        if (point[axis]-contact[axis])*sign <= 0:
            continue
        face = None
        narrow_steps = 0
        for step in range(math.ceil(core['core_radius'])+2, 100):
            q = list(contact)
            q[axis] += sign*step
            xx, yy = map(round, q)
            if not 3 <= xx < rgb.shape[1]-3 or not 3 <= yy < rgb.shape[0]-3:
                break
            if green[yy-1:yy+2, xx-1:xx+2].any():
                break
            if not component[yy, xx]:
                if narrow_steps >= 6:
                    face = list(q)
                    face[axis] -= sign
                break
            profile = component[yy, xx-3:xx+4] if axis == 1 else component[yy-3:yy+4, xx]
            if int(profile.sum()) > 5:
                if narrow_steps >= 6:
                    face = list(q)
                    face[axis] -= sign
                break
            narrow_steps += 1
        if face is None or min(abs(face[axis]-bounds[axis]), abs(face[axis]-bounds[axis+2])) > 8:
            continue
        proposals.append({'point': contact, 'body_face': face, 'core': core,
                          'red_component_bbox': stats[label, :4].tolist(),
                          'outline_vertices': polygon.reshape(-1, 2).tolist(),
                          'type_resolved': False, 'topology_authority': False})
    unique = {tuple(model['point']): model for model in proposals}
    return next(iter(unique.values())) if len(unique) == 1 else None


def refine_attached_port_junctions(output, rgb, origin, *, junctions, max_changes=8):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Attached port budget must be an integer in [0,32]')
    if origin != len(rgb) or not junctions or not max_changes:
        return result, report
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    pins = {(cid, key): [p['point']['x'], origin-p['point']['y']]
            for cid, group in output['pins'].items() for key, p in group.items()}
    members = {nid: set(parse_hypergraph(n['hyperGraph'], output['components'])) for nid, n in output['nets'].items()}
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    plans = []
    for cid, component in output['components'].items():
        if component['type'] not in {'net_input', 'net_output', 'net_short', 'net_bidirection'}:
            continue
        if set(output['pins'].get(cid, {})) != {'pin_1'}:
            continue
        owners = [nid for nid, refs in members.items() if cid+'.1' in refs]
        if len(owners) != 1:
            continue
        nid, point = owners[0], pins[cid, 'pin_1']
        model = measure_port_junction(rgb, boxes[cid], point, junctions)
        if model is None:
            continue
        target = model['point']
        removed = [point, target]
        if any(identity != (cid, 'pin_1') and project(p, removed)[0] <= 3 for identity, p in pins.items()):
            continue
        a, b, w, h = model['red_component_bbox']
        if any(owner != cid and min(a+w, box[2]) > max(a, box[0]) and
               min(b+h, box[3]) > max(b, box[1]) for owner, box in boxes.items()):
            continue
        blocked = False
        for node in junctions:
            q = node['point']
            if isinstance(q, dict):
                q = [q['x'], q['y']]
            if project(q, removed)[0] <= 2 and (node.get('connected') is not True or math.dist(q, target) > 2):
                blocked = True
        updates = []
        for owner, eid, segment in edges:
            for end, q in enumerate(segment):
                if math.dist(q, point) <= 2:
                    distance, t, _ = project(target, segment)
                    if owner != nid or distance > 1 or not 0 < t < 1:
                        blocked = True
                    updates.append({'edge': eid, 'end': end, 'before': q})
            if owner != nid and project(target, segment)[0] <= 2:
                blocked = True
        branches = [segment for owner, _, segment in edges if owner == nid and
                    min(math.dist(q, target) for q in segment) <= 2 and math.dist(*segment) > model['core']['core_radius']+2]
        if blocked or not updates or not branches:
            continue
        direction = np.array(point)-np.array(target)
        if not any(abs(float(np.dot(np.array(s[1])-np.array(s[0]), direction))) <= 2*math.dist(*s)
                   for s in branches):
            continue
        plans.append({'component': cid, 'net': nid, 'before': point, 'after': target,
                      'updates': updates, 'evidence': model})
    body_uses = Counter(tuple(p['evidence']['red_component_bbox']) for p in plans)
    endpoint_uses = Counter((p['net'], u['edge'], u['end']) for p in plans for u in p['updates'])
    plans = [p for p in plans if body_uses[tuple(p['evidence']['red_component_bbox'])] == 1 and
             all(endpoint_uses[p['net'], u['edge'], u['end']] == 1 for u in p['updates'])]
    if len(plans) > max_changes:
        return result, report
    for plan in plans:
        x, y = plan['after']
        value = {'x': float(x), 'y': float(origin-y)}
        result['pins'][plan['component']]['pin_1']['point'] = dict(value)
        for update in plan['updates']:
            result['nets'][plan['net']]['edges'][update['edge']][update['end']] = dict(value)
        report['changes'].append(plan)
    return result, report
