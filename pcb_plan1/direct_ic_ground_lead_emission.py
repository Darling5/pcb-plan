"""Separate a source-proven direct IC/GND symbol lead from wire output.

Only existing coincident terminals in one existing net are considered. No pin
identity, location, component, membership, or reference annotation is changed.
"""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph
from .ground_geometry import _horizontal_ground_candidates
from .pin_transition_evidence import observe_pin_colour_transition
from .polar_node_lead_emission import _unbranched_red_stem
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def _closed_source_frame(mask, box):
    a,b,c,d = box
    if not (16 <= c-a <= 1024 and 16 <= d-b <= 1024):
        return None
    left,top = max(0,math.floor(a)-4),max(0,math.floor(b)-4)
    right,bottom = min(mask.shape[1],math.ceil(c)+5),min(mask.shape[0],math.ceil(d)+5)
    contours,tree = cv2.findContours(mask[top:bottom,left:right].astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    choices = []
    for i,contour in enumerate(contours):
        if tree[0][i][3] < 0:
            continue
        polygon = cv2.approxPolyDP(contour,.02*cv2.arcLength(contour,True),True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        vertices = polygon.reshape(-1,2)+[left,top]
        lo,hi = vertices.min(axis=0),vertices.max(axis=0)
        if min(hi-lo) < 12 or max(abs(float(x)-y) for x,y in zip([*lo,*hi],box)) > 3:
            continue
        corners = [[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]]
        if any(min(math.dist(v,q) for q in corners) > 3 for v in vertices):
            continue
        choices.append(dict(hole_vertices=vertices.tolist(),hole_bbox=[float(v) for v in [*lo,*hi]]))
    return choices[0] if len(choices) == 1 else None


def _ground_bar_face(red, dark_red, model):
    box,tip = model
    sign = 1 if tip[1] > (box[1]+box[3])/2 else -1
    hint = tip[1]-20*sign
    left,right = max(0,math.floor(box[0])),min(red.shape[1],math.ceil(box[2]))
    if right-left < 12:
        return None
    rows = [y for y in range(max(0,round(hint)-3),min(red.shape[0],round(hint)+4))
            if red[y,left:right].sum() >= .75*(right-left)]
    if not rows or np.any(np.diff(rows) != 1):
        return None
    y = max(rows) if sign > 0 else min(rows)
    cx = round(tip[0])
    if not 5 <= cx < red.shape[1]-5:
        return None
    centres = []
    for step in range(1,8):
        yy = y+sign*step
        if not 0 <= yy < red.shape[0]:
            continue
        xs = np.flatnonzero(dark_red[yy,cx-4:cx+5])
        if 1 <= len(xs) <= 5 and not np.any(np.diff(xs) != 1) and xs[0] > 0 and xs[-1] < 8:
            centres.append(float(np.median(xs)+cx-4))
    if len(centres) < 3 or max(centres)-min(centres) > 1:
        return None
    return dict(point=[float(np.median(centres)),float(y)],outward=sign,
                measured_bar_rows=rows,observed_stem_centres=centres)


def suppress_direct_ic_ground_leads(output,rgb,origin,*,junctions=None,max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded direct IC/GND lead emission budget required')
    result = copy.deepcopy(output)
    report = dict(changes=[],rejected=[])
    if junctions is None or max_changes == 0 or origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return result,report
    points = {cid+'.'+key.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
              for cid,g in output['pins'].items() for key,p in g.items()}
    edges = [(nid,eid,[[p['x'],origin-p['y']] for p in line])
             for nid,net in output['nets'].items() for eid,line in net['edges'].items()]
    if len(points) > 8192 or len(edges) > 8192:
        return result,dict(changes=[],rejected=[dict(reason='geometry_budget')])
    owners = defaultdict(list)
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            owners[ref].append(nid)
    boxes = {cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
             for cid,c in output['components'].items()}
    grounds = [cid for cid,c in output['components'].items() if c['type'] == 'gnd'
               and set(output['pins'].get(cid,{})) == {'pin_1'}]
    bins = defaultdict(list)
    for gid in grounds:
        q = points[gid+'.1']
        bins[(math.floor(q[0]/4),math.floor(q[1]/4))].append(gid)
    candidate_pairs = {}
    for cid,c in output['components'].items():
        group = output['pins'].get(cid,{})
        if c['type'] != 'box' or not 3 <= len(group) <= 256:
            continue
        pairs = []
        for key in group:
            ref = cid+'.'+key.removeprefix('pin_')
            p = points[ref]
            bx,by = math.floor(p[0]/4),math.floor(p[1]/4)
            close = [gid for dx in (-1,0,1) for dy in (-1,0,1) for gid in bins.get((bx+dx,by+dy),[])
                     if math.dist(p,points[gid+'.1']) <= 3]
            if len(close) == 1 and len(owners[ref]) == 1 and owners[ref] == owners[close[0]+'.1']:
                pairs.append((ref,close[0]))
        if pairs:
            candidate_pairs[cid] = pairs
    if not candidate_pairs:
        return result,report
    pixels = rgb.astype(np.int16)
    red = _red_mask(rgb)
    dark = (pixels[:,:,0] > pixels[:,:,1]+25) & (pixels[:,:,0] > pixels[:,:,2]+20) & (pixels[:,:,0] > 60)
    green = (pixels[:,:,1] > pixels[:,:,0]+25) & (pixels[:,:,1] > pixels[:,:,2]+25)
    ground_models = _horizontal_ground_candidates(red.astype(np.uint8)*255)
    models = {gid:[m for m in ground_models if max(abs(a-b) for a,b in zip(m[0],boxes[gid])) <= 3] for gid in grounds}
    model_claims = Counter(tuple(m[0]) for choices in models.values() for m in choices)
    blank = np.zeros_like(red)
    plans = []
    attempts = 0
    for cid,close_pairs in candidate_pairs.items():
        group = output['pins'][cid]
        refs = [cid+'.'+key.removeprefix('pin_') for key in group]
        frame = _closed_source_frame(dark,boxes[cid])
        if frame is None:
            continue
        a,b,cx,d = boxes[cid]
        if any(other != cid and min(cx,bx[2]) > max(a,bx[0]) and min(d,bx[3]) > max(b,bx[1]) for other,bx in boxes.items()):
            continue
        peers = []
        for ref in refs:
            proof = observe_pin_colour_transition(rgb,points[ref],boxes[cid])
            if proof['accepted'] and not any(math.dist(points[ref],v['point']) < 8 for v in peers):
                peers.append(dict(pin=ref,point=points[ref],proof=proof))
        if len(peers) < 2:
            continue
        for ref,gid in close_pairs:
            attempts += 1
            if attempts > 128:
                return result,dict(changes=[],rejected=[dict(reason='contact_budget')])
            gref = gid+'.1'
            if len(owners[ref]) != 1 or owners[ref] != owners[gref] or len(models[gid]) != 1:
                continue
            model = models[gid][0]
            if model_claims[tuple(model[0])] != 1:
                continue
            name = group['pin_'+ref[len(cid)+1:]].get('pinname','')
            if str(name).upper().replace(' ','') in {'','NC','N/C','DNC','NO_CONNECT'}:
                continue
            face = body_end(points[ref],boxes[cid])
            ground = _ground_bar_face(red,dark,model)
            if face is None or ground is None or abs(face[0]-points[ref][0]) > .01:
                continue
            base = ground['point']
            if not 8 <= ground['outward']*(face[1]-base[1]) <= 128 or abs(face[0]-base[0]) > 2:
                continue
            stem = [face,base]
            if any(project(points[r],stem)[0] > 2 or not min(face[1],base[1]) < points[r][1] < max(face[1],base[1]) for r in (ref,gref)):
                continue
            if not raw_colour_connected(dark,blank,stem) or not _unbranched_red_stem(dark,face,base,0):
                continue
            samples = np.rint(np.linspace(face,base,math.ceil(math.dist(*stem))+1)).astype(int)
            xs,ys = samples.T
            if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()
                    or not dark[ys,xs].all() or green[ys,xs].any()):
                continue
            if any(other not in {ref,gref} and project(q,stem)[0] <= 2 for other,q in points.items()):
                continue
            if any(project(j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']],stem)[0] <= 2 for j in junctions):
                continue
            if any(other not in {cid,gid} and ((xs >= bx[0]) & (xs <= bx[2]) & (ys >= bx[1]) & (ys <= bx[3])).any() for other,bx in boxes.items()):
                continue
            nid = owners[ref][0]
            candidates = []
            gb = boxes[gid]
            in_ground = lambda q:gb[0] <= q[0] <= gb[2] and gb[1] <= q[1] <= gb[3]
            for onid,eid,line in edges:
                if onid != nid or math.dist(*line) < 8 or not any(in_ground(q) for q in line):
                    continue
                if any(project(points[r],line)[0] > 2 for r in (ref,gref)):
                    continue
                if any(not in_ground(q) and project(q,stem)[0] > 2 for q in line):
                    continue
                protected = False
                for wn,we,wire in edges:
                    if (wn,we) == (nid,eid):
                        continue
                    if segment_hits(stem,wire) or any(project(q,stem)[0] <= 2 for q in wire):
                        protected = True
                        break
                if not protected:
                    candidates.append(dict(component=cid,pin=ref,ground_pin=gref,net=nid,edge=eid,before=line,
                        closed_frame=frame,visible_peer_transitions=peers,ground_body=model[0],ground_bar=ground,
                        source_red_stem=stem,pin_identity_changed=False))
            if len(candidates) == 1:
                plans.extend(candidates)
    if len(plans) > max_changes:
        return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    counts = Counter((p['net'],p['edge']) for p in plans)
    for plan in plans:
        if counts[(plan['net'],plan['edge'])] == 1:
            del result['nets'][plan['net']]['edges'][plan['edge']]
            report['changes'].append(plan)
    return result,report
