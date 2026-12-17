"""Source-only contact and wire evidence for directly connected outlined ports."""
import math
import copy
from collections import Counter, defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .paired_node_wire_evidence import _green_arms
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import collinear_coverage, raw_colour_connected
from .topology import project, segment_hits


def measure_outlined_port_contact(rgb, box, point):
    h, w = rgb.shape[:2]
    a, b, c, d = box
    if not (8 <= c-a <= 160 and 8 <= d-b <= 160):
        return None
    # Include the entire eight-pixel contact search, three-pixel outward run,
    # and the connectivity corridor even when the supplied box clips the tip.
    left, top = max(0, math.floor(a)-16), max(0, math.floor(b)-16)
    right, bottom = min(w, math.ceil(c)+17), min(h, math.ceil(d)+17)
    p = rgb[top:bottom, left:right].astype(np.int16)
    ink = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    contours, tree = cv2.findContours(ink.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    models = []
    for i, contour in enumerate(contours):
        if tree[0][i][3] < 0 or cv2.contourArea(contour) < 20:
            continue
        polygon = cv2.approxPolyDP(contour, .03*cv2.arcLength(contour, True), True)
        if len(polygon) != 5 or not cv2.isContourConvex(polygon):
            continue
        vertices = polygon.reshape(-1, 2)+[left, top]
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        if min(high-low) < 8 or any(low[j] < box[j]-3 or high[j] > box[j+2]+3 for j in (0, 1)):
            continue
        axis = int(np.argmax(high-low))
        if (high[axis]-low[axis]) < 1.1*(high[1-axis]-low[1-axis]):
            continue
        tips = []
        for index, v in enumerate(vertices):
            rest = np.delete(vertices, index, axis=0)
            if (min(abs(v[axis]-rest[:, axis])) >= 3 and
                abs(v[1-axis]-(low[1-axis]+high[1-axis])/2) <= 2 and math.dist(v, point) <= 8):
                tips.append(v)
        if len(tips) != 1:
            continue
        tip = tips[0]
        direction = np.zeros(2, dtype=int)
        direction[axis] = -1 if tip[axis] < (low[axis]+high[axis])/2 else 1
        for step in range(1, 9):
            q = tip+step*direction
            local = q-[left, top]
            x, y = map(int, local)
            ray = [local+n*direction for n in range(3)]
            if not all(2 <= xx < ink.shape[1]-2 and 2 <= yy < ink.shape[0]-2 and green[yy, xx] for xx, yy in ray):
                continue
            if math.dist(q, point) > 6 or not raw_colour_connected(ink, np.zeros_like(ink), [(tip-[left, top]).tolist(), local.tolist()]):
                continue
            models.append(dict(point=q.astype(float).tolist(), outward=direction.tolist(),
                tip=tip.astype(float).tolist(), hole_vertices=vertices.tolist(),
                hole_bbox=[float(low[0]), float(low[1]), float(high[0]), float(high[1])]))
            break
    return models[0] if len(models) == 1 else None


def observe_outlined_port_wires(output, rgb, origin):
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
    ports = [cid for cid, c in output['components'].items() if c['type'] in
             {'net_input', 'net_output', 'net_short', 'net_bidirection'} and set(output['pins'].get(cid, {})) == {'pin_1'}]
    if len(ports) > 256:
        return reject('port_inventory_budget')
    models = {cid: measure_outlined_port_contact(rgb, boxes[cid], points[cid+'.1']) for cid in ports}
    claims = Counter(tuple(m['hole_bbox']) for m in models.values() if m)
    p = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    ink = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    blank = np.zeros_like(red)
    proposals = []
    attempts = 0
    cache = {}
    for cid, model in models.items():
        ref = cid+'.1'
        if model is None or claims[tuple(model['hole_bbox'])] != 1 or len(owners[ref]) != 1:
            continue
        body = model['hole_bbox']
        if any(other != cid and min(body[2], b[2]) > max(body[0], b[0]) and
               min(body[3], b[3]) > max(body[1], b[1]) for other, b in boxes.items()):
            continue
        nid = owners[ref][0]
        contact = model['point']
        direction = np.asarray(model['outward'])
        axis = int(np.argmax(abs(direction)))
        candidates = {}
        for onid, _, edge in edges:
            if onid != nid:
                continue
            for end in edge:
                delta = np.asarray(end)-contact
                if not (8 <= np.dot(delta, direction) <= 64 and abs(delta[1-axis]) <= 2):
                    continue
                attempts += 1
                if attempts > 128:
                    return reject('node_proof_budget')
                key = tuple(end)
                if key not in cache:
                    node = attached_junction_centre(red, green, end, radii=radii)
                    cache[key] = dict(node, strong_green_arms=_green_arms(green, node)) if node else None
                node = cache[key]
                if node and math.dist(node['point'], end) <= 2:
                    candidates[tuple(node['point'])] = node
        plans = []
        for node in candidates.values():
            centre = node['point']
            radius = math.ceil(node['core_radius'])+1
            line = [contact, centre]
            if (abs(centre[1-axis]-contact[1-axis]) > 1.5 or len(node['strong_green_arms']) < 2
                    or collinear_coverage(line, [e for n, _, e in edges if n == nid]) > .05):
                continue
            samples = np.rint(np.linspace(*line, math.ceil(math.dist(*line))+1)).astype(int)
            xs, ys = samples.T
            if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                continue
            interior = np.linalg.norm(samples-np.asarray(centre), axis=1) > radius
            if interior.sum() < 3 or not green[ys[interior], xs[interior]].all() or not raw_colour_connected(ink, blank, line):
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
                                  port_contact=model, node=node, visible_green_interior=int(interior.sum())))
        if len(plans) == 1:
            proposals.extend(plans)
    return dict(proposals=proposals, rejected=[], prediction_mutation_authorized=False)


def restore_outlined_port_wires(output, rgb, origin, *, junctions=None, max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded outlined-port wire budget required')
    result = copy.deepcopy(output)
    report = dict(added=[], rejected=[])
    if junctions is None or max_changes == 0:
        return result, report
    plans = []
    for row in observe_outlined_port_wires(output, rgb, origin)['proposals']:
        centre = row['node']['point']
        radius = math.ceil(row['node']['core_radius'])+1
        protected = any(project(j['point'] if not isinstance(j['point'], dict) else [j['point']['x'], j['point']['y']], row['segment'])[0] <= 3
                        and (j.get('connected') is not True or math.dist(j['point'] if not isinstance(j['point'], dict) else [j['point']['x'], j['point']['y']], centre) > radius)
                        for j in junctions)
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
