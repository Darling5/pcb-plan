"""Recover a short missing T arm only at an isolated physical junction disk."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np
import cv2

from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def recover_disk_wire_bridges(output, rgb, origin, *, junctions=None, max_changes=4, split_proven_trunks=False):
    """Merge proven T contacts; optionally represent their trunk as two segments."""
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 16:
        raise ValueError('Disk bridge budget must be an integer in [0,16]')
    if not isinstance(split_proven_trunks, bool):
        raise ValueError('Proven trunk split mode must be boolean')
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if junctions is None or max_changes == 0:
        return result, report
    red = _red_mask(rgb)
    green, _ = green_wire_mask(rgb)
    labels, disks = raw_junction_disks(red)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    blank = np.zeros_like(green)
    components = output['components']
    refs = {nid: parse_hypergraph(net['hyperGraph'], components) for nid, net in output['nets'].items()}
    owners = defaultdict(set)
    for nid, group in refs.items():
        for ref in group:
            owners[ref].add(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    pins = [[p['point']['x'], origin-p['point']['y']] for group in output['pins'].values() for p in group.values()]
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]] for c in components.values()]
    nodes = [(list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']],
              j.get('connected')) for j in junctions]
    rejected = Counter()
    plans = []
    p = rgb.astype(np.int16)
    mixed = (np.minimum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+10) & (p.max(axis=2)-p.min(axis=2) > 25)
    for label, disk in disks.items():
        centre = disk['centre']
        if radii[round(centre[1]), round(centre[0])] < 3:
            rejected['not_filled_disk_core'] += 1
            continue
        a, b, c, d = disk['bbox']
        radius = max(c-a, d-b)/2
        disk_red = labels == label
        # Raster blending at the one-pixel disk rim is measured ink, not a gap fill.
        rim = cv2.dilate(disk_red.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        disk_ink = disk_red | (rim & mixed)
        candidates = []
        for target, target_id, line in edges:
            axis = 0 if abs(line[0][1]-line[1][1]) <= 1 else 1 if abs(line[0][0]-line[1][0]) <= 1 else None
            if axis is None or project(centre, line)[0] > 2:
                continue
            cross = 1-axis
            for source, source_id, source_line in edges:
                if source == target:
                    continue
                for end, point in enumerate(source_line):
                    contact = list(point)
                    contact[cross] = sum(p[cross] for p in line)/2
                    length = math.dist(point, contact)
                    if (not 6 <= length <= 32 or math.dist(contact, centre) > 2
                            or project(contact, line)[0] > 1
                            or min(math.dist(contact, p) for p in line) < radius+6):
                        continue
                    arm = [point, contact]
                    # Only the isolated disk may supply red pixels, never a device lead.
                    if (colour_support(disk_red, green, arm)['green_support'] < .55
                            or not raw_colour_connected(disk_ink, green, arm)):
                        rejected['arm_not_continuous_green_to_disk'] += 1
                        continue
                    probes = []
                    for sign in (-1, 1):
                        near, far = list(contact), list(contact)
                        near[axis] += sign*(radius+2)
                        far[axis] += sign*(radius+6)
                        probes.append([near, far])
                    if any(colour_support(blank, green, probe)['green_support'] < .8
                           or not raw_colour_connected(blank, green, probe)
                           or not raw_colour_connected(disk_ink, green, [contact, probe[1]]) for probe in probes):
                        rejected['not_two_sided_green_trunk'] += 1
                        continue
                    other = source_line[1-end]
                    distance = math.dist(point, other)
                    if distance < 6:
                        continue
                    probe = [point[i]+6*(other[i]-point[i])/distance for i in range(2)]
                    if not raw_colour_connected(blank, green, [point, probe]):
                        continue
                    if (not refs[source] or not refs[target] or set(refs[source]) & set(refs[target])
                            or any(len(owners[r]) != 1 for r in refs[source]+refs[target])):
                        rejected['ambiguous_member_ownership'] += 1
                        continue
                    if any(project(pin, arm)[0] <= 2 for pin in pins):
                        rejected['pin_on_arm'] += 1
                        continue
                    lo = [min(p[i] for p in arm)-2 for i in range(2)]
                    hi = [max(p[i] for p in arm)+2 for i in range(2)]
                    if any(min(box[2], hi[0]) >= max(box[0], lo[0])
                           and min(box[3], hi[1]) >= max(box[1], lo[1]) for box in boxes):
                        rejected['body_on_arm'] += 1
                        continue
                    if any(project(node, arm)[0] <= 2 and (connected is not True or math.dist(node, contact) > 2)
                           for node, connected in nodes):
                        rejected['node_on_arm'] += 1
                        continue
                    competing = False
                    for nid, eid, existing in edges:
                        if (nid, eid) in {(source, source_id), (target, target_id)}:
                            continue
                        for sample in np.linspace(*arm, math.ceil(length)+1):
                            if project(sample, existing)[0] <= 2:
                                competing = True
                                break
                        if competing:
                            break
                    if competing:
                        rejected['other_edge_on_arm'] += 1
                        continue
                    candidates.append(dict(source_net=source, target_net=target, source_edge=source_id,
                                           target_edge=target_id, arm=arm, disk=disk, trunk_probes=probes,
                                           mixed_rim_pixels=int((disk_ink & ~disk_red & ~green).sum())))
        if len(candidates) == 1:
            plans.extend(candidates)
        elif candidates:
            rejected['ambiguous_disk_plan'] += 1
    uses = Counter(n for plan in plans for n in (plan['source_net'], plan['target_net']))
    plans = [plan for plan in plans if uses[plan['source_net']] == uses[plan['target_net']] == 1]
    if len(plans) > max_changes:
        rejected['budget_exceeded'] += len(plans)
        plans = []
    for plan in plans:
        source, target = plan['source_net'], plan['target_net']
        net = result['nets'][target]
        net['hyperGraph'] = '('+','.join(refs[target]+refs[source])+')'
        added = []
        for edge in [*output['nets'][source]['edges'].values(),
                     [{'x': float(x), 'y': float(origin-y)} for x, y in plan['arm']]]:
            index = 1
            while 'edge_'+str(index) in net['edges']:
                index += 1
            eid = 'edge_'+str(index)
            net['edges'][eid] = copy.deepcopy(edge)
            added.append(eid)
        del result['nets'][source]
        change = {**plan, 'added_edge_ids': added}
        if split_proven_trunks:
            eid = plan['target_edge']
            before = copy.deepcopy(net['edges'][eid])
            image_line = [[p['x'], origin-p['y']] for p in before]
            contact = list(project(plan['arm'][1], image_line)[2])
            point = {'x': float(contact[0]), 'y': float(origin-contact[1])}
            net['edges'][eid] = [before[0], point]
            index = 1
            while 'edge_'+str(index) in net['edges']:
                index += 1
            added_id = 'edge_'+str(index)
            net['edges'][added_id] = [copy.deepcopy(point), before[1]]
            change['trunk_split'] = dict(edge=eid, added_edge=added_id, before=image_line,
                                         parts=[[image_line[0], contact], [contact, image_line[1]]])
        report['changes'].append(change)
    report['rejected'] = dict(rejected)
    return result, report
