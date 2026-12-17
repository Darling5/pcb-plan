"""Trim overshot endpoints to a measured, already-connected T junction."""
import copy
import math

import cv2
import numpy as np

from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .topology import project


def trim_junction_overshoots(output, rgb, origin, *, junctions, max_changes=16):
    result = copy.deepcopy(output)
    report = {'changes': []}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Junction endpoint budget must be an integer in [0,32]')
    if origin != len(rgb) or not junctions or not max_changes:
        return result, report
    red = _red_mask(rgb)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    edges = [(nid, eid, [[q['x'], origin-q['y']] for q in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    pins = [[pin['point']['x'], origin-pin['point']['y']]
            for group in output['pins'].values() for pin in group.values()]
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for c in output['components'].values()]
    plans = {}
    for node in junctions:
        if node.get('connected') is not True:
            continue
        anchor = node['point']
        if isinstance(anchor, dict):
            anchor = [anchor['x'], anchor['y']]
        model = attached_junction_centre(red, green, anchor, radii=radii)
        if model is None or math.dist(anchor, model['point']) > 2:
            continue
        centre, radius = model['point'], model['core_radius']
        for nid, eid, segment in edges:
            distance, parameter, _ = project(centre, segment)
            if distance > 1 or not 0 < parameter < 1:
                continue
            axis = 0 if abs(segment[0][1]-segment[1][1]) <= 1 else 1 if abs(segment[0][0]-segment[1][0]) <= 1 else None
            if axis is None:
                continue
            for index, point in enumerate(segment):
                if not 2 < math.dist(point, centre) <= radius+2 or math.dist(segment[1-index], centre) < 3*radius:
                    continue
                removed = [centre, point]
                if any(project(pin, removed)[0] <= 3 for pin in pins):
                    continue
                if any(any(box[0]-1 <= q[0] <= box[2]+1 and box[1]-1 <= q[1] <= box[3]+1
                           for q in removed) for box in boxes):
                    continue
                blocked = False
                for marker in junctions:
                    q = marker['point']
                    if isinstance(q, dict):
                        q = [q['x'], q['y']]
                    if marker.get('connected') is not True and project(q, removed)[0] <= 2:
                        blocked = True
                if blocked:
                    continue
                branches = [(owner, other_id, other) for owner, other_id, other in edges
                            if (owner, other_id) != (nid, eid)
                            and min(math.dist(q, centre) for q in other) <= 2]
                if (not branches or any(owner != nid for owner, _, _ in branches) or
                        not any(abs(other[0][axis]-other[1][axis]) <= 1 and
                                math.dist(*other) > radius+2 for _, _, other in branches)):
                    continue
                if any((owner, other_id) != (nid, eid) and
                       min(math.dist(q, point) for q in other) <= 2 for owner, other_id, other in edges):
                    continue
                key = (nid, eid, index)
                proposal = {'net': nid, 'edge': eid, 'endpoint': index,
                            'before': list(point), 'after': list(centre), 'evidence': model}
                if key in plans and (plans[key] is None or plans[key]['after'] != proposal['after']):
                    plans[key] = None
                elif key not in plans:
                    plans[key] = proposal
    approved = [plan for plan in plans.values() if plan is not None]
    if len(approved) > max_changes:
        return result, report
    for plan in approved:
        point = plan['after']
        result['nets'][plan['net']]['edges'][plan['edge']][plan['endpoint']] = {
            'x': float(point[0]), 'y': float(origin-point[1])}
        report['changes'].append(plan)
    return result, report
