"""Observe wire truncation next to independently measured complete coils.

This observer does not change predictions or consume reference annotations.
"""
import math
import copy
from collections import defaultdict

import numpy as np

from .coil_contact_geometry import coil_contact_models
from .edarace_bridge import parse_hypergraph
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def observe_coil_wire_endpoints(output, rgb, origin):
    if origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return dict(proposals=[], rejected=['image_context_budget'])
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    if len(points) > 8192 or len(edges) > 8192:
        return dict(proposals=[], rejected=['geometry_budget'])
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners[ref].append(nid)
    models = coil_contact_models(rgb, nearest_terminal_contact=True,
        complete_arc_profile=True, axial_terminal_contact=True)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    blank = np.zeros_like(green)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    proposals = []
    for cid, c in output['components'].items():
        if c['type'] != 'l' or len(output['pins'].get(cid, {})) != 2:
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        matched = [m for m in models if all(min(math.dist(points[ref], q) for q in m['contacts']) <= 2
                                          for ref in refs)]
        if len(matched) != 1 or any(len(owners[ref]) != 1 for ref in refs):
            continue
        model = matched[0]
        mapping = [min(range(2), key=lambda i: math.dist(points[ref], model['contacts'][i])) for ref in refs]
        if len(set(mapping)) != 2:
            continue
        axis = 0 if model['orientation'] == 'h' else 1
        for ref, index in zip(refs, mapping):
            pin = points[ref]
            contact = model['contacts'][index]
            if model['terminal_junctions'][index] is not None:
                continue
            direction = -1 if index == 0 else 1
            nid = owners[ref][0]
            plans = []
            for enid, eid, line in edges:
                if enid != nid or abs(line[0][1-axis]-line[1][1-axis]) > 1:
                    continue
                for end_index, endpoint in enumerate(line):
                    gap = direction*(endpoint[axis]-contact[axis])
                    other = line[1-end_index]
                    if not (2 < gap <= 32 and abs(endpoint[1-axis]-contact[1-axis]) <= 1.5
                            and direction*(other[axis]-endpoint[axis]) >= 8):
                        continue
                    bridge = [endpoint, contact]
                    samples = np.rint(np.linspace(*bridge, math.ceil(math.dist(*bridge))+1)).astype(int)
                    xs, ys = samples.T
                    if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any()
                            or (ys >= rgb.shape[0]).any() or not green[ys, xs].all()
                            or not raw_colour_connected(green, blank, bridge)):
                        continue
                    if any(owner != ref and project(q, bridge)[0] <= 3 for owner, q in points.items()):
                        continue
                    if any(owner != cid and ((xs >= b[0]) & (xs <= b[2]) &
                           (ys >= b[1]) & (ys <= b[3])).any() for owner, b in boxes.items()):
                        continue
                    if any((onid, oeid) != (nid, eid) and
                           (segment_hits(bridge, wire) or any(project(q, bridge)[0] <= 2 for q in wire))
                           for onid, oeid, wire in edges):
                        continue
                    plans.append(dict(component=cid, pin=ref, net=nid, edge=eid,
                        end_index=end_index, before=line, measured_contact=contact,
                        unchanged_pin=pin, gap=gap, green_fraction=1., complete_coil=model))
            if len(plans) == 1:
                proposals.extend(plans)
    claims = defaultdict(int)
    for row in proposals:
        claims[(row['net'], row['edge'], row['end_index'])] += 1
    return dict(proposals=[row for row in proposals
                          if claims[(row['net'], row['edge'], row['end_index'])] == 1],
                rejected=[], prediction_mutation_authorized=False)


def restore_coil_wire_endpoints(output, rgb, origin, *, junctions=None, max_changes=8):
    """Extend existing edges only; preserve all terminals and net memberships."""
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded coil endpoint change budget required')
    result = copy.deepcopy(output)
    report = dict(changes=[], rejected=[])
    if junctions is None or max_changes == 0:
        return result, report
    observed = observe_coil_wire_endpoints(output, rgb, origin)
    proposals = []
    for row in observed['proposals']:
        bridge = [row['before'][row['end_index']], row['measured_contact']]
        if any(project(j['point'] if not isinstance(j['point'], dict)
                       else [j['point']['x'], j['point']['y']], bridge)[0] <= 3 for j in junctions):
            report['rejected'].append(dict(component=row['component'], reason='junction_in_gap'))
            continue
        proposals.append(row)
    if len(proposals) > max_changes:
        return result, dict(changes=[], rejected=[dict(reason='change_budget')])
    for row in proposals:
        x, y = row['measured_contact']
        result['nets'][row['net']]['edges'][row['edge']][row['end_index']] = dict(x=float(x), y=float(origin-y))
        report['changes'].append(row)
    return result, report
