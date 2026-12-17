"""Experimental representation-only splits at already connected disk branches."""
import copy
import math
from collections import Counter, defaultdict

from .green_wire_layer import green_wire_mask
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .short_wire_review import raw_colour_connected
from .topology import project


def split_existing_disk_branches(output, rgb, origin, *, max_changes=16):
    """Use pixels and existing same-net branches only; never add connectivity."""
    if type(max_changes) is not int or not 0 <= max_changes <= 32:
        raise ValueError('Disk split budget must be an integer in [0,32]')
    if origin != rgb.shape[0]:
        raise ValueError('Continuous image coordinate origin required')
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not max_changes:
        return result, report
    green, _ = green_wire_mask(rgb)
    labels, disks = raw_junction_disks(_red_mask(rgb))
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for c in output['components'].values()]
    plans, rejected = [], Counter()

    def rail_present(point, direction, radius):
        hits = []
        for offset in range(math.ceil(radius)+2, math.ceil(radius)+9):
            x, y = [round(point[k]+direction[k]*offset) for k in range(2)]
            if not (1 <= x < green.shape[1]-1 and 1 <= y < green.shape[0]-1):
                return False
            hits.append(bool(green[y-1:y+2, x-1:x+2].any()))
        return all(hits)

    for label, disk in disks.items():
        centre = disk['centre']
        radius = max(disk['bbox'][2]-disk['bbox'][0], disk['bbox'][3]-disk['bbox'][1])/2
        if any(a-3 <= centre[0] <= c+3 and b-3 <= centre[1] <= d+3 for a, b, c, d in boxes):
            rejected['component_near_disk'] += 1
            continue
        contacts = [(nid, eid, line) for nid, eid, line in edges if project(centre, line)[0] <= 2]
        trunks = [(nid, eid, line) for nid, eid, line in contacts
                  if min(math.dist(centre, q) for q in line) > radius+9]
        if len(trunks) != 1:
            continue
        nid, eid, line = trunks[0]
        axis = 0 if abs(line[0][1]-line[1][1]) <= 1 else 1 if abs(line[0][0]-line[1][0]) <= 1 else None
        if axis is None or any(other != nid for other, _, _ in contacts):
            rejected['ambiguous_ownership_or_axis'] += 1
            continue
        cut = list(project(centre, line)[2])
        directions = [[sign if k == axis else 0 for k in range(2)] for sign in (-1, 1)]
        branches = []
        for _, other_id, branch in contacts:
            if other_id == eid:
                continue
            for end, point in enumerate(branch):
                other = branch[1-end]
                if (math.dist(point, cut) <= 2 and abs(other[axis]-cut[axis]) <= 2
                        and abs(other[1-axis]-cut[1-axis]) > radius+9
                        and raw_colour_connected(labels == label, green, [cut, other])):
                    branches.append([0 if k == axis else (1 if other[k] > cut[k] else -1)
                                     for k in range(2)])
        if not branches or not all(rail_present(cut, direction, radius)
                                   for direction in directions+branches):
            rejected['no_existing_pixel_supported_branch'] += 1
            continue
        plans.append(dict(net=nid, edge=eid, cut=cut))
    if len(plans) > max_changes:
        report['rejected'] = {'budget_exceeded': len(plans)}
        return result, report
    groups = defaultdict(list)
    for plan in plans:
        groups[plan['net'], plan['edge']].append(plan['cut'])
    for (nid, eid), cuts in groups.items():
        original = output['nets'][nid]['edges'][eid]
        start = [original[0]['x'], origin-original[0]['y']]
        cuts.sort(key=lambda point: math.dist(start, point))
        points = [original[0], *[{'x': float(x), 'y': float(origin-y)} for x, y in cuts], original[1]]
        net = result['nets'][nid]
        net['edges'][eid] = points[:2]
        for first, last in zip(points[1:], points[2:]):
            index = 1
            while 'edge_'+str(index) in net['edges']:
                index += 1
            net['edges']['edge_'+str(index)] = [copy.deepcopy(first), copy.deepcopy(last)]
    report['changes'] = plans
    report['rejected'] = dict(rejected)
    return result, report
