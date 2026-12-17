"""Plan raw-pixel T branches from new pin regions to existing isolated testpoints."""
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph, split_ref
from .green_wire_layer import green_wire_mask
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def supported_path(path, green, red):
    """Undilated support, allowing only the target's own red contact at path start."""
    contact = np.zeros_like(red)
    x, y = map(round, path[0])
    if not 1 <= x < red.shape[1]-1 or not 1 <= y < red.shape[0]-1:
        return False
    contact[y-1:y+2, x-1:x+2] = red[y-1:y+2, x-1:x+2]
    travelled = 0
    for a, b in zip(path, path[1:]):
        length = math.dist(a, b)
        if length < 1e-6:
            continue
        axis = 0 if abs(a[1]-b[1]) <= 1e-6 else 1
        for i, p in enumerate(np.linspace(a, b, math.ceil(length)+1)):
            x, y = map(round, p)
            if not 1 <= x < green.shape[1]-1 or not 1 <= y < green.shape[0]-1:
                return False
            ys, xs = (slice(y-1, y+2), x) if axis == 0 else (y, slice(x-1, x+2))
            if not (green[ys, xs].any() or travelled+i < 2 and contact[ys, xs].any()):
                return False
        if not raw_colour_connected(contact, green, [a, b]):
            return False
        travelled += math.ceil(length)
    return True


def plan_testpoint_branches(output, proposals, rgb, y_origin):
    green, _ = green_wire_mask(rgb)
    red = _red_mask(rgb)
    to_image = lambda p: [p['x'], y_origin-p['y']]
    pins = {cid+'.'+key.removeprefix('pin_'): to_image(pin['point'])
            for cid, group in output['pins'].items() for key, pin in group.items()}
    owners = {}
    for nid, net in output['nets'].items():
        refs = parse_hypergraph(net['hyperGraph'], output['components'])
        if len(refs) == 1 and not net['edges']:
            owners.setdefault(refs[0], []).append(nid)
    edges = [[to_image(p) for p in edge] for net in output['nets'].values() for edge in net['edges'].values()]
    plans, reviews = {}, []
    for proposal in proposals:
        wire = [to_image(p) for p in proposal['edge']]
        source, _ = split_ref(proposal['ref'], output['components'])
        valid = []
        for ref, point in pins.items():
            target, _ = split_ref(ref, output['components'])
            if output['components'][target]['type'] != 'testpoint' or len(owners.get(ref, [])) != 1:
                continue
            distance, parameter, join = project(point, wire)
            if not 3 <= distance <= 32 or not 0 < parameter < 1:
                continue
            along = 0 if abs(wire[0][1]-wire[1][1]) <= 1e-6 else 1
            supported = []
            for offset in range(-32, 33):
                junction = list(join)
                junction[along] = round(point[along])+offset
                if project(junction, wire)[0] > 1e-6 or min(math.dist(junction, p) for p in wire) < 3:
                    continue
                corner = list(point)
                corner[along] = junction[along]
                path = [point, corner, junction] if math.dist(point, corner) > 1e-6 else [point, junction]
                if supported_path(path, green, red):
                    supported.append(path)
            if not supported:
                continue
            positions = [p[-1][along] for p in supported]
            if max(positions)-min(positions) > 3:
                continue  # Multiple separated routes are not a unique observed branch.
            path = min(supported, key=lambda p: abs(p[-1][along]-float(np.median(positions))))
            segments = list(zip(path, path[1:]))
            if any(r != ref and any(project(p, line)[0] <= 3 for line in segments) for r, p in pins.items()):
                continue
            if any(segment_hits(line, e) or min(project(p, e)[0] for p in line) <= 3
                   or min(project(p, line)[0] for p in e) <= 3 for line in segments for e in edges):
                continue
            blocked = False
            for cid, component in output['components'].items():
                if cid in {source, target}:
                    continue
                a, b, c, d = component['bbox']
                box = [a, y_origin-d, c, y_origin-b]
                if any(all(min(max(line[0][k], line[1][k]), box[k+2]+2)
                       >= max(min(line[0][k], line[1][k]), box[k]-2) for k in (0, 1)) for line in segments):
                    blocked = True
                    break
            if blocked:
                continue
            junction = path[-1]
            geometry = [[wire[0], junction], [junction, wire[1]], *segments]
            valid.append(dict(target_ref=ref, target_net=owners[ref][0],
                              edges=[[dict(x=p[0], y=y_origin-p[1]) for p in line] for line in geometry],
                              bend_count=len(path)-2, distinct_supported_routes=1))
        reviews.append(dict(ref=proposal['ref'], supported_targets=[v['target_ref'] for v in valid]))
        if len(valid) == 1:
            plans[proposal['ref']] = valid[0]
    counts = Counter(p['target_ref'] for p in plans.values())
    plans = {ref: p for ref, p in plans.items() if counts[p['target_ref']] == 1}
    return dict(plans=plans, reviews=reviews, mutates_input=False)
