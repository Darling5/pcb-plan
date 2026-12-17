"""Observe missing coil-to-node wire branches without reading annotations."""
import copy
import math
from collections import defaultdict

import cv2
import numpy as np

from .coil_contact_geometry import coil_contact_models
from .edarace_bridge import parse_hypergraph
from .paired_node_wire_evidence import _green_arms
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import collinear_coverage, raw_colour_connected
from .topology import project, segment_hits


def observe_coil_node_wires(output, rgb, origin):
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
    models = coil_contact_models(rgb, nearest_terminal_contact=True,
        complete_arc_profile=True, axial_terminal_contact=True)
    p = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    chromatic = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    blank = np.zeros_like(green)
    proposals = []
    attempts = 0
    cache = {}
    for cid, c in output['components'].items():
        if c['type'] != 'l' or len(output['pins'].get(cid, {})) != 2:
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        matched = [m for m in models if all(min(math.dist(points[ref], q) for q in m['contacts']) <= 2 for ref in refs)]
        if len(matched) != 1 or any(len(owners[ref]) != 1 for ref in refs):
            continue
        model = matched[0]
        mapping = [min(range(2), key=lambda i: math.dist(points[ref], model['contacts'][i])) for ref in refs]
        if len(set(mapping)) != 2:
            continue
        axis = 0 if model['orientation'] == 'h' else 1
        for ref, index in zip(refs, mapping):
            pin_name = output['pins'][cid]['pin_'+ref[len(cid)+1:]].get('pinname', '')
            if str(pin_name).upper().replace(' ', '') in {'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
                continue
            contact = model['contacts'][index]
            direction = -1 if index == 0 else 1
            nid = owners[ref][0]
            candidates = {}
            for onid, _, edge in edges:
                if onid != nid or abs(edge[0][axis]-edge[1][axis]) > 2:
                    continue
                for end in edge:
                    if not (8 <= direction*(end[axis]-contact[axis]) <= 64
                            and abs(end[1-axis]-contact[1-axis]) <= 2):
                        continue
                    attempts += 1
                    if attempts > 128:
                        return reject('node_proof_budget')
                    key = tuple(end)
                    if key not in cache:
                        node = attached_junction_centre(red, green, end, radii=radii)
                        cache[key] = dict(node, strong_green_arms=_green_arms(green, node)) if node else None
                    node = cache[key]
                    if node is not None:
                        candidates[tuple(node['point'])] = node
            plans = []
            for centre, node in candidates.items():
                centre = list(centre)
                line = [contact, centre]
                radius = math.ceil(node['core_radius'])+1
                if (abs(centre[1-axis]-contact[1-axis]) > 1.5 or len(node['strong_green_arms']) < 2
                        or collinear_coverage(line, [e for n, _, e in edges if n == nid]) > .05):
                    continue
                samples = np.rint(np.linspace(*line, math.ceil(math.dist(*line))+1)).astype(int)
                xs, ys = samples.T
                if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                    continue
                interior = np.linalg.norm(samples-np.asarray(centre), axis=1) > radius
                if interior.sum() < 3 or not green[ys[interior], xs[interior]].all():
                    continue
                if not raw_colour_connected(chromatic, blank, line):
                    continue
                if any(((xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])).any() for b in boxes.values()):
                    continue
                if any(other != ref and project(q, line)[0] <= 3 and
                       not (owners[other] == [nid] and math.dist(q, centre) <= radius) for other, q in points.items()):
                    continue
                protected = False
                for onid, _, edge in edges:
                    hits = [*segment_hits(line, edge), *[q for q in edge if project(q, line)[0] <= 2]]
                    if any(onid != nid or math.dist(q, centre) > radius for q in hits):
                        protected = True
                        break
                if not protected:
                    plans.append(dict(component=cid, pin=ref, net=nid, segment=line,
                                      node=node, complete_coil=model, visible_green_interior=int(interior.sum())))
            if len(plans) == 1:
                proposals.extend(plans)
    return dict(proposals=proposals, rejected=[], prediction_mutation_authorized=False)


def restore_coil_node_wires(output, rgb, origin, *, junctions=None, max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded coil-node branch budget required')
    result = copy.deepcopy(output)
    report = dict(added=[], rejected=[])
    if junctions is None or max_changes == 0:
        return result, report
    plans = []
    for row in observe_coil_node_wires(output, rgb, origin)['proposals']:
        centre = row['node']['point']
        radius = math.ceil(row['node']['core_radius'])+1
        protected = False
        for j in junctions:
            point = j['point'] if not isinstance(j['point'], dict) else [j['point']['x'], j['point']['y']]
            if project(point, row['segment'])[0] <= 3 and (j.get('connected') is not True or math.dist(point, centre) > radius):
                protected = True
                break
        if protected:
            report['rejected'].append(dict(pin=row['pin'], reason='junction_conflict'))
        else:
            plans.append(row)
    if len(plans) > max_changes:
        return result, dict(added=[], rejected=[dict(reason='change_budget')])
    for row in plans:
        edges = result['nets'][row['net']]['edges']
        key = next('edge_'+str(i) for i in range(1, len(edges)+2) if 'edge_'+str(i) not in edges)
        edges[key] = [dict(x=float(x), y=float(origin-y)) for x, y in row['segment']]
        report['added'].append(dict(**row, edge=key))
    return result, report
