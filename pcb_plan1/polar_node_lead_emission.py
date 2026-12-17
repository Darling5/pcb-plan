"""Suppress only complete-model polar-capacitor leads at retained wire nodes."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .paired_node_wire_evidence import _green_arms
from .polar_capacitor_evidence import observe_polar_capacitor_core
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def _unbranched_red_stem(mask, face, centre, radius):
    axis = round(face[0])
    if face[1] > centre[1]:
        top, bottom = math.ceil(centre[1]+radius+2), math.floor(face[1]-3)
    else:
        top, bottom = math.ceil(face[1]+3), math.floor(centre[1]-radius-2)
    if bottom-top < 3 or not 6 <= axis < mask.shape[1]-6:
        return False
    crop = mask[top:bottom+1, axis-6:axis+7]
    _, labels = cv2.connectedComponents(crop.astype(np.uint8), connectivity=8)
    seeds = set(np.unique(labels[:,5:8]))-{0}
    if len(seeds) != 1:
        return False
    owned = labels == next(iter(seeds))
    return not owned[:, :3].any() and not owned[:, 10:].any()


def suppress_polar_node_leads(output, rgb, origin, *, junctions=None, max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded polar-node lead emission budget required')
    result = copy.deepcopy(output)
    report = dict(changes=[], rejected=[])
    if junctions is None or max_changes == 0 or origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return result, report
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    caps = [cid for cid, c in output['components'].items() if c['type'] == 'c']
    if len(points) > 8192 or len(edges) > 8192 or len(caps) > 64:
        return result, dict(changes=[], rejected=[dict(reason='inventory_budget')])
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners[ref].append(nid)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    models = {}
    for cid in caps:
        if len(output['pins'].get(cid, {})) != 2:
            continue
        a, b, c, d = boxes[cid]
        model = observe_polar_capacitor_core(rgb, [(a+c)/2, (b+d)/2])
        if model['accepted']:
            models[cid] = model
    claims = Counter(tuple(m['body_bbox']) for m in models.values())
    pixels = rgb.astype(np.int16)
    red = _red_mask(rgb)
    dark_red = (pixels[:, :, 0] > pixels[:, :, 1]+25) & (pixels[:, :, 0] > pixels[:, :, 2]+20) & (pixels[:, :, 0] > 60)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    chromatic = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
    radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
    blank = np.zeros_like(red)
    plans = []
    for cid, model in models.items():
        a, b, c, d = model['body_bbox']
        if claims[(a,b,c,d)] != 1 or any(other != cid and min(c, bx[2]) > max(a, bx[0]) and min(d, bx[3]) > max(b, bx[1]) for other, bx in boxes.items()):
            continue
        refs = sorted((cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]), key=lambda r: points[r][1])
        if any(len(owners[ref]) != 1 for ref in refs) or owners[refs[0]] == owners[refs[1]]:
            continue
        faces = model['body_contacts']
        if (points[refs[0]][1] > b-6 or points[refs[1]][1] < d+6 or
                any(abs(points[ref][0]-face[0]) > 3 for ref, face in zip(refs, faces))):
            continue
        inside = lambda q: a <= q[0] <= c and b <= q[1] <= d
        for ref, face in zip(refs, faces):
            name = output['pins'][cid]['pin_'+ref[len(cid)+1:]].get('pinname', '')
            if str(name).upper().replace(' ', '') in {'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
                continue
            point = points[ref]
            if not 8 <= math.dist(point, face) <= 96:
                continue
            node = attached_junction_centre(red, green, point, radii=radii)
            if node is None or math.dist(node['point'], point) > 3:
                continue
            centre = node['point']
            radius = math.ceil(node['core_radius'])+1
            arms = _green_arms(green, node)
            if len(arms) < 2:
                continue
            nid = owners[ref][0]
            candidates = []
            for onid, eid, line in edges:
                if onid != nid or math.dist(*line) < 8:
                    continue
                ends = [(x,y) for x,y in (line,line[::-1]) if math.dist(x,centre) <= 2 and inside(y)]
                if len(ends) != 1 or max(abs(q[0]-face[0]) for q in line) > 2:
                    continue
                samples = np.rint(np.linspace(*line, math.ceil(math.dist(*line))+1)).astype(int)
                xs, ys = samples.T
                if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                    continue
                interior = np.array([not inside(q) and math.dist(q,centre) > radius for q in samples])
                if interior.sum() < 3 or not dark_red[ys[interior],xs[interior]].all() or green[ys[interior],xs[interior]].any():
                    continue
                if not raw_colour_connected(dark_red, blank, [face, centre]):
                    continue
                if not _unbranched_red_stem(dark_red, face, centre, radius):
                    continue
                if any(other != cid and ((xs >= bx[0]) & (xs <= bx[2]) & (ys >= bx[1]) & (ys <= bx[3])).any() for other, bx in boxes.items()):
                    continue
                if any(other != ref and project(q,line)[0] <= 2 and not (owners[other] == [nid] and math.dist(q,centre) <= radius) for other,q in points.items()):
                    continue
                protected = False
                for j in junctions:
                    q = j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]
                    if project(q,line)[0] <= 2 and (j.get('connected') is not True or math.dist(q,centre) > radius):
                        protected = True
                outlets = set()
                for wn,we,wire in edges:
                    if (wn,we) == (nid,eid):
                        continue
                    hits = [*segment_hits(line,wire), *[q for q in wire if project(q,line)[0] <= 2]]
                    if any(wn != nid or math.dist(q,centre) > radius for q in hits):
                        protected = True
                    if wn != nid:
                        continue
                    for near,far in (wire,wire[::-1]):
                        delta = np.asarray(far)-near
                        if math.dist(near,centre) > 2 or math.dist(near,far) < radius+8:
                            continue
                        axis = int(np.argmax(abs(delta)))
                        if abs(delta[1-axis]) > 2:
                            continue
                        direction = [0,0]
                        direction[axis] = 1 if delta[axis] > 0 else -1
                        q = (np.asarray(centre)+(radius+3)*np.asarray(direction)).tolist()
                        x,y = map(round,q)
                        if (direction in arms and 1 <= x < rgb.shape[1]-1 and 1 <= y < rgb.shape[0]-1
                                and green[y-1:y+2,x-1:x+2].any()
                                and raw_colour_connected(chromatic,blank,[centre,q])):
                            outlets.add(tuple(direction))
                if not protected and len(outlets) >= 2:
                    candidates.append(dict(component=cid,pin=ref,net=nid,edge=eid,before=line,
                        complete_core=model,node=node,retained_green_outlets=[list(v) for v in sorted(outlets)],
                        owned_dark_red_interior=int(interior.sum()),pin_identity_changed=False))
            if len(candidates) == 1:
                plans.extend(candidates)
    if len(plans) > max_changes:
        return result, dict(changes=[], rejected=[dict(reason='change_budget')])
    counts = Counter((p['net'],p['edge']) for p in plans)
    for plan in plans:
        if counts[(plan['net'],plan['edge'])] == 1:
            del result['nets'][plan['net']]['edges'][plan['edge']]
            report['changes'].append(plan)
    return result, report
