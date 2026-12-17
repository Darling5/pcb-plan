"""Read-only evidence for a missing green span between two measured pin nodes."""
import math
import copy
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .edarace_bridge import parse_hypergraph
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import collinear_coverage, raw_colour_connected
from .topology import project, segment_hits


def _green_arms(green, node):
    arms = []
    start = math.ceil(node['core_radius'])+2
    blank = np.zeros_like(green)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ray = [[round(node['point'][0]+dx*step), round(node['point'][1]+dy*step)]
               for step in range(start, start+5)]
        if any(not 2 <= x < green.shape[1]-2 or not 2 <= y < green.shape[0]-2 for x, y in ray):
            continue
        if (all(green[y-1:y+2, x-1:x+2].any() for x, y in ray)
                and raw_colour_connected(green, blank, [ray[0], ray[-1]])):
            arms.append([dx, dy])
    return arms


def observe_paired_node_wires(output, rgb, origin):
    reject = lambda reason: dict(proposals=[], rejected=[reason], prediction_mutation_authorized=False)
    if origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return reject('image_context_budget')
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    names = {cid+'.'+key.removeprefix('pin_'): str(p.get('pinname', '')).upper().replace(' ', '')
             for cid, group in output['pins'].items() for key, p in group.items()}
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    if len(points) > 8192 or len(edges) > 8192 or not points:
        return reject('geometry_budget')
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners[ref].append(nid)
    refs = list(points)
    pairs = sorted(cKDTree(list(points.values())).query_pairs(64))
    if len(pairs) > 2048:
        return reject('pair_budget')
    p = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    chromatic = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for c in output['components'].values()]
    cache = {}
    proposals = []
    for i, j in pairs:
        first, second = refs[i], refs[j]
        if any(names[ref] in {'NC', 'N/C', 'DNC', 'NO_CONNECT'} for ref in (first, second)):
            continue
        if len(owners[first]) != 1 or owners[first] != owners[second]:
            continue
        a, b = points[first], points[second]
        if not (12 <= math.dist(a, b) <= 64 and min(abs(a[k]-b[k]) for k in (0, 1)) <= 1):
            continue
        nid = owners[first][0]
        if collinear_coverage([a, b], [e for n, _, e in edges if n == nid]) > .05:
            continue
        for ref in (first, second):
            if ref not in cache:
                cache[ref] = attached_junction_centre(red, green, points[ref], radii=radii)
        nodes = [cache[first], cache[second]]
        if any(node is None or math.dist(node['point'], point) > 2 for node, point in zip(nodes, (a, b))):
            continue
        nodes = [dict(node, strong_green_arms=_green_arms(green, node)) for node in nodes]
        line = [node['point'] for node in nodes]
        if min(abs(line[0][k]-line[1][k]) for k in (0, 1)) > 1:
            continue
        if collinear_coverage(line, [e for n, _, e in edges if n == nid]) > .05:
            continue
        samples = np.rint(np.linspace(*line, math.ceil(math.dist(*line))+1)).astype(int)
        xs, ys = samples.T
        if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
            continue
        interior = np.ones(len(samples), dtype=bool)
        for node in nodes:
            interior &= np.linalg.norm(samples-np.asarray(node['point']), axis=1) > math.ceil(node['core_radius'])+1
        if interior.sum() < 3 or not green[ys[interior], xs[interior]].all():
            continue
        if not raw_colour_connected(chromatic, np.zeros_like(red), line):
            continue
        if any(((xs >= box[0]) & (xs <= box[2]) & (ys >= box[1]) & (ys <= box[3])).any() for box in boxes):
            continue
        if any(ref not in (first, second) and project(q, line)[0] <= 3 for ref, q in points.items()):
            continue
        protected = False
        for onid, _, edge in edges:
            hits = [*segment_hits(line, edge), *[q for q in edge if project(q, line)[0] <= 2]]
            if any(onid != nid or min(math.dist(q, node['point']) for node in nodes) > 2 for q in hits):
                protected = True
                break
        if not protected:
            proposals.append(dict(pins=[first, second], net=nid, segment=line,
                                  nodes=nodes, visible_green_interior=int(interior.sum())))
    return dict(proposals=proposals, rejected=[], prediction_mutation_authorized=False)


def restore_paired_node_wires(output, rgb, origin, *, junctions=None, max_changes=16):
    if type(max_changes) is not int or not 0 <= max_changes <= 32:
        raise ValueError('Bounded paired-node wire budget required')
    result = copy.deepcopy(output)
    report = dict(added=[], rejected=[])
    if junctions is None or max_changes == 0:
        return result, report
    plans = []
    for row in observe_paired_node_wires(output, rgb, origin)['proposals']:
        nodes = row['nodes']
        positions = [(j, j['point'] if not isinstance(j['point'], dict)
                      else [j['point']['x'], j['point']['y']]) for j in junctions]
        verdicts = [[j for j, point in positions if math.dist(point, node['point']) <= 2] for node in nodes]
        if any(any(j.get('connected') is not True for j in values) or
               not values and len(node['strong_green_arms']) < 2 for values, node in zip(verdicts, nodes)):
            report['rejected'].append(dict(pins=row['pins'], reason='missing_connected_node_verdict'))
            continue
        if any(j.get('connected') is not True and
               any(math.dist(point, node['point']) <= math.ceil(node['core_radius'])+1 for node in nodes)
               for j, point in positions):
            report['rejected'].append(dict(pins=row['pins'], reason='conflicting_node_verdict'))
            continue
        if any(project(point, row['segment'])[0] <= 3 and
               all(math.dist(point, node['point']) > math.ceil(node['core_radius'])+1 for node in nodes)
               for _, point in positions):
            report['rejected'].append(dict(pins=row['pins'], reason='interior_junction'))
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
