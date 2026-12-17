"""Observe a complete hollow-LED terminal's missing span to a green bend."""
import math
import copy
from collections import defaultdict

import numpy as np

from .edarace_bridge import parse_hypergraph
from .hollow_led_geometry import hollow_led_body
from .pin_transition_evidence import observe_pin_colour_transition
from .short_wire_review import collinear_coverage, raw_colour_connected
from .topology import project, segment_hits


def observe_owned_terminal_bend_wires(output, rgb, origin):
    reject = lambda reason: dict(proposals=[], rejected=[reason], prediction_mutation_authorized=False)
    if origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return reject('image_context_budget')
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    if len(points) > 8192 or len(edges) > 8192:
        return reject('geometry_budget')
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners[ref].append(nid)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    chromatic = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    blank = np.zeros_like(green)
    proposals = []
    attempts = 0
    for cid, component in output['components'].items():
        if component['type'] != 'led' or len(output['pins'].get(cid, {})) != 2:
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        model = hollow_led_body(rgb, boxes[cid], owned_center=np.mean([points[r] for r in refs], axis=0).tolist(),
                                junction_terminal_contacts=True)
        if model is None or any(len(owners[r]) != 1 for r in refs):
            continue
        measured = list(model['pins'].values())
        matches = [[i for i, pin in enumerate(measured) if math.dist(points[r], pin['point']) <= 3] for r in refs]
        if any(len(m) != 1 for m in matches) or len({m[0] for m in matches}) != 2:
            continue
        for ref, match in zip(refs, matches):
            pin_name = output['pins'][cid]['pin_'+ref[len(cid)+1:]].get('pinname', '')
            if str(pin_name).upper().replace(' ', '') in {'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
                continue
            point = points[ref]
            proof = observe_pin_colour_transition(rgb, point, boxes[cid])
            if not proof['accepted'] or measured[match[0]].get('junction_terminal_evidence'):
                continue
            direction = np.asarray(proof['outward'])
            axis = int(np.argmax(abs(direction)))
            nid = owners[ref][0]
            plans = {}
            for enid, eid, edge in edges:
                if enid != nid or abs(edge[0][axis]-edge[1][axis]) > 1:
                    continue
                for end_index, corner in enumerate(edge):
                    delta = np.asarray(corner)-point
                    if not (8 <= np.dot(delta, direction) <= 96 and abs(delta[1-axis]) <= 1.5):
                        continue
                    attempts += 1
                    if attempts > 128:
                        return reject('proof_budget')
                    line = [point, corner]
                    if collinear_coverage(line, [e for n, _, e in edges if n == nid]) > .05:
                        continue
                    samples = np.rint(np.linspace(*line, math.ceil(math.dist(*line))+1)).astype(int)
                    xs, ys = samples.T
                    if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                        continue
                    interior = np.linalg.norm(samples-np.asarray(point), axis=1) > 3
                    if interior.sum() < 3 or not green[ys[interior], xs[interior]].all():
                        continue
                    if not raw_colour_connected(chromatic, blank, line):
                        continue
                    far = edge[1-end_index]
                    length = math.dist(corner, far)
                    if length < 8:
                        continue
                    near = (np.asarray(corner)+(np.asarray(far)-corner)*6/length).tolist()
                    if not raw_colour_connected(green, blank, [corner, near]):
                        continue
                    ray = np.rint(np.linspace(corner, near, 7)).astype(int)
                    if not all(0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and green[y, x] for x, y in ray):
                        continue
                    if any(((xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])).any() for b in boxes.values()):
                        continue
                    if any(other != ref and project(q, line)[0] <= 3 for other, q in points.items()):
                        continue
                    protected = False
                    for onid, oeid, wire in edges:
                        hits = [*segment_hits(line, wire), *[q for q in wire if project(q, line)[0] <= 2]]
                        if any(onid != nid or math.dist(q, corner) > 2 for q in hits):
                            protected = True
                            break
                    if not protected:
                        plans[tuple(corner)] = dict(component=cid, pin=ref, net=nid, segment=line,
                            corner_edge=eid, complete_body=model, transition=proof,
                            visible_green_interior=int(interior.sum()))
            if len(plans) == 1:
                proposals.extend(plans.values())
    return dict(proposals=proposals, rejected=[], prediction_mutation_authorized=False)


def restore_owned_terminal_bend_wires(output, rgb, origin, *, junctions=None, max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded terminal-bend wire budget required')
    result = copy.deepcopy(output)
    report = dict(added=[], rejected=[])
    if junctions is None or max_changes == 0:
        return result, report
    plans = []
    for row in observe_owned_terminal_bend_wires(output, rgb, origin)['proposals']:
        if any(project(j['point'] if not isinstance(j['point'], dict)
                       else [j['point']['x'], j['point']['y']], row['segment'])[0] <= 3 for j in junctions):
            report['rejected'].append(dict(pin=row['pin'], reason='junction_on_bend_span'))
            continue
        plans.append(row)
    if len(plans) > max_changes:
        return result, dict(added=[], rejected=[dict(reason='change_budget')])
    for row in plans:
        edges = result['nets'][row['net']]['edges']
        key = next('edge_'+str(i) for i in range(1, len(edges)+2) if 'edge_'+str(i) not in edges)
        edges[key] = [dict(x=float(x), y=float(origin-y)) for x, y in row['segment']]
        report['added'].append(dict(**row, edge=key))
    return result, report
