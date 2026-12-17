"""Restore underreaching wire ends to independently observed filled nodes."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .edarace_bridge import parse_hypergraph, split_ref
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import raw_colour_connected, collinear_coverage
from .topology import project, segment_hits


def _node_arms(mask, node, blank):
    arms = []
    start = math.ceil(node['core_radius'])+2
    for direction in ((1,0),(-1,0),(0,1),(0,-1)):
        ray = [np.rint(np.asarray(node['point'])+step*np.asarray(direction)).astype(int)
               for step in range(start,start+5)]
        if any(not 2 <= x < mask.shape[1]-2 or not 2 <= y < mask.shape[0]-2 for x,y in ray):
            continue
        if all(mask[y-1:y+2,x-1:x+2].any() for x,y in ray) and raw_colour_connected(mask,blank,[ray[0].tolist(),ray[-1].tolist()]):
            arms.append(list(direction))
    return arms


def restore_owned_node_wire_endpoints(output,rgb,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0 <= max_changes <= 32:
        raise ValueError('Bounded node endpoint change budget required')
    result = copy.deepcopy(output)
    report = dict(changes=[],rejected=[])
    if junctions is None or max_changes == 0 or origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return result,report
    points = {cid+'.'+key.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
              for cid,g in output['pins'].items() for key,p in g.items()}
    edges = [(nid,eid,[[p['x'],origin-p['y']] for p in line])
             for nid,net in output['nets'].items() for eid,line in net['edges'].items()]
    if not points or len(points) > 8192 or len(edges) > 8192:
        return result,report
    owners = defaultdict(list)
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            owners[ref].append(nid)
    refs = list(points)
    tree = cKDTree(list(points.values()))
    boxes = [[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for c in output['components'].values()]
    positions = [(j,j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]) for j in junctions]
    pixels = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (pixels[:,:,1] > pixels[:,:,0]+25) & (pixels[:,:,1] > pixels[:,:,2]+25)
    ink = (np.maximum(pixels[:,:,0],pixels[:,:,1]) > pixels[:,:,2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
    radii = cv2.distanceTransform(red.astype(np.uint8),cv2.DIST_L2,5)
    blank = np.zeros_like(red)
    cache = {}
    plans = []
    attempts = 0
    for nid,eid,line in edges:
        if math.dist(*line) < 12 or min(abs(np.asarray(line[0])-line[1])) > 1:
            continue
        for end_index,endpoint in enumerate(line):
            nearby = [refs[i] for i in tree.query_ball_point(endpoint,12) if owners[refs[i]] == [nid]]
            if not nearby or min(math.dist(points[r],endpoint) for r in nearby) <= 2:
                continue
            attempts += 1
            if attempts > 256:
                return result,dict(changes=[],rejected=[dict(reason='node_proof_budget')])
            key = tuple(endpoint)
            if key not in cache:
                cache[key] = attached_junction_centre(red,green,endpoint,radii=radii)
            node = cache[key]
            if node is None:
                continue
            centre = node['point']
            radius = math.ceil(node['core_radius'])+2
            distance = math.dist(endpoint,centre)
            if not 2 < distance <= radius:
                continue
            anchors = [refs[i] for i in tree.query_ball_point(centre,2) if owners[refs[i]] == [nid]]
            if not anchors:
                continue
            if any(str(output['pins'][cid]['pin_'+number].get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}
                   for cid,number in (split_ref(ref,output['components']) for ref in anchors)):
                continue
            verdicts = [j for j,q in positions if math.dist(q,centre) <= 2]
            if any(j.get('connected') is not True for j in verdicts):
                continue
            ink_arms = _node_arms(ink,node,blank)
            green_arms = _node_arms(green,node,blank)
            if not verdicts and not (len(ink_arms) >= 3 and green_arms and
                    len({split_ref(ref,output['components'])[0] for ref in anchors}) >= 2):
                continue
            far = line[1-end_index]
            # Use the infinite supporting line here: the segment projection
            # helper clamps t and cannot distinguish an underreaching end.
            vector = np.asarray(line[1])-line[0]
            t = float(np.dot(np.asarray(centre)-line[0],vector)/np.dot(vector,vector))
            cross = float(np.linalg.norm(np.asarray(centre)-(np.asarray(line[0])+t*vector)))
            if cross > 2 or (t >= 0 if end_index == 0 else t <= 1):
                continue
            delta = np.asarray(far)-centre
            axis = int(np.argmax(abs(delta)))
            direction = [0,0]
            direction[axis] = 1 if delta[axis] > 0 else -1
            if direction not in green_arms or np.linalg.norm(delta) < radius+8:
                continue
            outlet = (np.asarray(centre)+(radius+5)*np.asarray(direction)).tolist()
            if not raw_colour_connected(ink,blank,[centre,outlet]):
                continue
            bridge = [centre,endpoint]
            if not raw_colour_connected(ink,blank,bridge):
                continue
            x,y = map(round,endpoint)
            if not 1 <= x < rgb.shape[1]-1 or not 1 <= y < rgb.shape[0]-1 or not green[y-1:y+2,x-1:x+2].any():
                continue
            path = np.rint(np.linspace(*bridge,math.ceil(distance)+1)).astype(int)
            xs,ys = path.T
            if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                continue
            if any(((xs >= a) & (xs <= c) & (ys >= b) & (ys <= d)).any() for a,b,c,d in boxes):
                continue
            if any(owners[refs[i]] != [nid] for i in tree.query_ball_point(centre,radius)
                   if project(points[refs[i]],bridge)[0] <= 2):
                continue
            if any(project(q,bridge)[0] <= 2 and (j.get('connected') is not True or math.dist(q,centre) > radius) for j,q in positions):
                continue
            protected = False
            other_edges = []
            for onid,oeid,wire in edges:
                if (onid,oeid) == (nid,eid):
                    continue
                if onid == nid:
                    other_edges.append(wire)
                hits = [*segment_hits(bridge,wire), *[q for q in wire if project(q,bridge)[0] <= 2]]
                if any(onid != nid or math.dist(q,centre) > radius for q in hits):
                    protected = True
                    break
            if protected or collinear_coverage(bridge,other_edges) > .05:
                continue
            plans.append(dict(net=nid,edge=eid,end_index=end_index,before=line,measured_node=node,
                              anchors=anchors,source_ink_arms=ink_arms,source_green_arms=green_arms))
    if len(plans) > max_changes:
        return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    counts = Counter((p['net'],p['edge'],p['end_index']) for p in plans)
    for p in plans:
        if counts[(p['net'],p['edge'],p['end_index'])] != 1:
            continue
        x,y = p['measured_node']['point']
        result['nets'][p['net']]['edges'][p['edge']][p['end_index']] = dict(x=float(x),y=float(origin-y))
        report['changes'].append(p)
    return result,report
