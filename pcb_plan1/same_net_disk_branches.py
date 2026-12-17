"""Recover raw green passive-terminal branches without changing net membership."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .capacitor_contact_geometry import capacitor_contact_models
from .edarace_bridge import parse_hypergraph
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .resistor_contact_geometry import rectangular_resistor_contacts
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def exclusive_branch_plans(plans):
    edge_uses = Counter((p['net'], p['trunk_edge']) for p in plans)
    pin_uses = Counter(p['pin'] for p in plans)
    conflicts = set()
    for i, first in enumerate(plans):
        for j in range(i+1, len(plans)):
            second = plans[j]
            if any(segment_hits(a, b) or any(project(q, b)[0] <= 3 for q in a)
                   or any(project(q, a)[0] <= 3 for q in b)
                   for a in zip(first['branch'], first['branch'][1:])
                   for b in zip(second['branch'], second['branch'][1:])):
                conflicts.update((i, j))
    return [p for i, p in enumerate(plans) if i not in conflicts and pin_uses[p['pin']] == 1
            and edge_uses[p['net'], p['trunk_edge']] == 1]


def measured_terminals(output, rgb, origin):
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    caps = capacitor_contact_models(rgb, allow_plate_join_flare=True)
    models = {}
    for cid, c in output['components'].items():
        if c['type'] not in {'r', 'c'} or len(output['pins'].get(cid, {})) != 2:
            continue
        a, b, d, e = boxes[cid]
        x, y = (a+d)/2, (b+e)/2
        if c['type'] == 'r':
            radius = 2*max(d-a, e-b)
            model = rectangular_resistor_contacts(rgb, [x, y], [x-radius, y-radius, x+radius, y+radius],
                                                  allow_dark_red=True)
            choices = [model] if model is not None else []
        else:
            choices = [m for m in caps if m['body_bbox'][0] <= x <= m['body_bbox'][2]
                       and m['body_bbox'][1] <= y <= m['body_bbox'][3]]
        if len(choices) == 1:
            models[cid] = choices[0]
    claims = Counter(tuple(m['body_bbox']) for m in models.values())
    terminals = {}
    for cid, model in models.items():
        if claims[tuple(model['body_bbox'])] != 1:
            continue
        contacts = [p['point'] if isinstance(p, dict) else p for p in model['contacts']]
        matches = {}
        for key, pin in output['pins'][cid].items():
            point = [pin['point']['x'], origin-pin['point']['y']]
            indices = [i for i, contact in enumerate(contacts) if math.dist(point, contact) <= 3]
            if len(indices) == 1:
                matches[cid+'.'+key.removeprefix('pin_')] = indices[0]
        if len(matches) == 2 and len(set(matches.values())) == 2:
            terminals.update({ref: dict(point=contacts[index], component=cid, model=model)
                              for ref, index in matches.items()})
    return terminals


def recover_same_net_disk_branches(output, rgb, origin, *, junctions=None, max_changes=16):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Same-net disk branch budget must be an integer in [0,32]')
    if junctions is None or origin != rgb.shape[0] or not max_changes:
        return result, report
    p = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    mixed = (np.minimum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+10) & (p.max(axis=2)-p.min(axis=2) > 25)
    labels, disks = raw_junction_disks(red)
    blank = np.zeros_like(green)
    owners = defaultdict(set)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners[ref].add(nid)
    edges = [(nid, eid, [[q['x'], origin-q['y']] for q in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    pins = {cid+'.'+key.removeprefix('pin_'): [pin['point']['x'], origin-pin['point']['y']]
            for cid, group in output['pins'].items() for key, pin in group.items()}
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for c in output['components'].values()]
    terminals = measured_terminals(output, rgb, origin)
    plans, rejected = [], Counter()
    for label, disk in disks.items():
        centre = disk['centre']
        radius = max(disk['bbox'][2]-disk['bbox'][0], disk['bbox'][3]-disk['bbox'][1])/2
        disk_mask = labels == label
        rim = cv2.dilate(disk_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        disk_ink = disk_mask | (rim & mixed)
        choices = []
        trunks = [(nid, eid, line) for nid, eid, line in edges if project(centre, line)[0] <= 2
                  and min(math.dist(centre, q) for q in line) > radius+6]
        if len(trunks) != 1:
            continue
        nid, eid, line = trunks[0]
        axis = 0 if abs(line[0][1]-line[1][1]) <= 1 else 1 if abs(line[0][0]-line[1][0]) <= 1 else None
        if axis is None:
            continue
        cut = list(project(centre, line)[2])
        probes = [[cut, [cut[k]+(sign*(radius+7) if k == axis else 0) for k in range(2)]]
                  for sign in (-1, 1)]
        if any(not raw_colour_connected(disk_ink, green, probe) or
               colour_support(blank, green, probe)['green_support'] < .35 for probe in probes):
            continue
        for ref, terminal in terminals.items():
            point = terminal['point']
            if owners[ref] != {nid} or not 8 <= math.dist(point, cut) <= 64:
                continue
            if abs(point[axis]-cut[axis]) > 8 or abs(point[1-axis]-cut[1-axis]) < radius+5:
                continue
            elbow = list(cut)
            elbow[1-axis] = point[1-axis]
            path = [cut, point] if abs(point[axis]-cut[axis]) <= 1.5 else [cut, elbow, point]
            arms = list(zip(path, path[1:]))
            allowed = disk_ink.copy()
            x, y = map(round, point)
            a, b, c, d = max(0, x-3), max(0, y-3), min(rgb.shape[1], x+4), min(rgb.shape[0], y+4)
            allowed[b:d, a:c] |= red[b:d, a:c] | mixed[b:d, a:c]
            if any(not raw_colour_connected(allowed, green, arm) for arm in arms):
                rejected['raw_green_path_missing'] += 1
                continue
            if colour_support(blank, green, arms[0])['green_support'] < .55:
                rejected['insufficient_green_branch'] += 1
                continue
            protected = any(other != ref and any(project(q, arm)[0] <= 3 for arm in arms)
                            for other, q in pins.items())
            for node in junctions:
                q = node['point']
                if isinstance(q, dict):
                    q = [q['x'], q['y']]
                if any(project(q, arm)[0] <= 3 for arm in arms) and (
                        node.get('connected') is not True or math.dist(q, cut) > 3):
                    protected = True
            for onid, oeid, other in edges:
                if (onid, oeid) == (nid, eid):
                    continue
                if any(any(project(q, arm)[0] <= 3 for q in other) or segment_hits(arm, other)
                       for arm in arms):
                    protected = True
            for box in boxes:
                corners = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
                if any(any(box[0] <= q[0] <= box[2] and box[1] <= q[1] <= box[3] for q in arm)
                       or any(segment_hits(arm, [corners[i], corners[(i+1) % 4]]) for i in range(4)) for arm in arms):
                    protected = True
            if protected:
                rejected['protected_branch_interval'] += 1
                continue
            choices.append(dict(net=nid, trunk_edge=eid, trunk=line, cut=cut, branch=[list(q) for q in path],
                                pin=ref, disk=disk, terminal_model=terminal['model']))
        if len(choices) == 1:
            plans.extend(choices)
        elif choices:
            rejected['ambiguous_terminal_branch'] += 1
    exclusive = exclusive_branch_plans(plans)
    rejected['conflicting_batch_plans'] += len(plans)-len(exclusive)
    plans = exclusive
    if len(plans) > max_changes:
        rejected['budget_exceeded'] += len(plans)
        plans = []
    for plan in plans:
        net = result['nets'][plan['net']]
        convert = lambda point: {'x': float(point[0]), 'y': float(origin-point[1])}
        first, last = plan['trunk']
        net['edges'][plan['trunk_edge']] = [convert(first), convert(plan['cut'])]
        additions = [[plan['cut'], last], *zip(plan['branch'], plan['branch'][1:])]
        for edge in additions:
            index = 1
            while 'edge_'+str(index) in net['edges']:
                index += 1
            net['edges']['edge_'+str(index)] = [convert(q) for q in edge]
    report['changes'] = plans
    report['rejected'] = dict(rejected)
    return result, report
