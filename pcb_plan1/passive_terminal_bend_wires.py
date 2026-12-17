"""Restore observed short R/C terminal-to-corner wires, never white gaps."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .capacitor_contact_geometry import capacitor_contact_models
from .edarace_bridge import parse_hypergraph
from .resistor_contact_geometry import rectangular_resistor_contacts
from .short_wire_review import collinear_coverage, raw_colour_connected
from .topology import project, segment_hits


def _passive_bodies(output,rgb,boxes,eligible):
    caps = capacitor_contact_models(rgb,allow_plate_join_flare=True) if any(
        output['components'][cid]['type'] == 'c' for cid in eligible) else []
    models = {}
    for cid in eligible:
        component = output['components'][cid]
        a,b,c,d = boxes[cid]
        centre = [(a+c)/2,(b+d)/2]
        if component['type'] == 'r':
            radius = 2*max(c-a,d-b)
            model = rectangular_resistor_contacts(rgb,centre,
                [centre[0]-radius,centre[1]-radius,centre[0]+radius,centre[1]+radius],allow_dark_red=True)
            if model is None or max(abs(x-y) for x,y in zip(model['body_bbox'],boxes[cid])) > 3:
                continue
            axis = 0 if model['orientation'] == 'h' else 1
            contacts = [v['point'] for v in model['contacts']]
            faces = [list(q) for q in contacts]
            faces[0][axis] = model['body_bbox'][axis]
            faces[1][axis] = model['body_bbox'][axis+2]-1
        else:
            choices = [m for m in caps if m['body_bbox'][0] <= centre[0] <= m['body_bbox'][2]
                       and m['body_bbox'][1] <= centre[1] <= m['body_bbox'][3]]
            if len(choices) != 1:
                continue
            model = choices[0]
            axis = 0 if model['orientation'] == 'h' else 1
            contacts = model['contacts']
            faces = [list(line[0]) for line in model['lead_segments']]
        if len(contacts) == 2:
            models[cid] = dict(model=model,axis=axis,contacts=contacts,faces=faces)
    return models


def _one_raw_polyline(ink,points):
    left,top = math.floor(min(p[0] for p in points))-2,math.floor(min(p[1] for p in points))-2
    right,bottom = math.ceil(max(p[0] for p in points))+3,math.ceil(max(p[1] for p in points))+3
    if left < 0 or top < 0 or right > ink.shape[1] or bottom > ink.shape[0]:
        return False
    local = np.rint(np.asarray(points)-[left,top]).astype(np.int32)
    corridor = np.zeros((bottom-top,right-left),dtype=np.uint8)
    cv2.polylines(corridor,[local],False,1,3)
    _,labels = cv2.connectedComponents((ink[top:bottom,left:right] & (corridor > 0)).astype(np.uint8),connectivity=8)
    groups = [set(np.unique(labels[y-1:y+2,x-1:x+2]))-{0} for x,y in local]
    return bool(groups) and len(set.intersection(*groups)) == 1


def observe_passive_terminal_bends(output,rgb,origin):
    reject = lambda reason:dict(proposals=[],rejected=[reason],prediction_mutation_authorized=False)
    if origin != rgb.shape[0] or rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return reject('image_context_budget')
    points = {cid+'.'+key.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
              for cid,g in output['pins'].items() for key,p in g.items()}
    edges = [(nid,eid,[[p['x'],origin-p['y']] for p in line])
             for nid,net in output['nets'].items() for eid,line in net['edges'].items()]
    if len(points) > 8192 or len(edges) > 8192 or not edges:
        return reject('geometry_budget')
    owners = defaultdict(list)
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            owners[ref].append(nid)
    boxes = {cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
             for cid,c in output['components'].items()}
    ends = [(nid,eid,which,line[which],line[1-which]) for nid,eid,line in edges for which in (0,1)]
    tree = cKDTree([v[3] for v in ends])
    eligible = []
    for cid,c in output['components'].items():
        if c['type'] not in {'r','c'} or len(output['pins'].get(cid,{})) != 2:
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        if any(len(owners[r]) != 1 for r in refs) or owners[refs[0]] == owners[refs[1]]:
            continue
        if any(2 <= math.dist(points[r],ends[i][3]) <= 32 and owners[r] == [ends[i][0]]
               for r in refs for i in tree.query_ball_point(points[r],32)):
            eligible.append(cid)
    if len(eligible) > 128:
        return reject('body_inventory_budget')
    models = _passive_bodies(output,rgb,boxes,eligible)
    claims = Counter(tuple(v['model']['body_bbox']) for v in models.values())
    pix = rgb.astype(np.int16)
    red = (pix[:,:,0] > pix[:,:,1]+25) & (pix[:,:,0] > pix[:,:,2]+20) & (pix[:,:,0] > 60)
    green = (pix[:,:,1] > pix[:,:,0]+25) & (pix[:,:,1] > pix[:,:,2]+25)
    ink = (np.maximum(pix[:,:,0],pix[:,:,1]) > pix[:,:,2]+25) & (pix.max(axis=2)-pix.min(axis=2) > 25)
    blank = np.zeros_like(red)
    proposals = []
    attempts = 0
    for cid,measured in models.items():
        model = measured['model']
        body = model['body_bbox']
        if claims[tuple(body)] != 1 or any(other != cid and min(body[2],b[2]) > max(body[0],b[0])
                and min(body[3],b[3]) > max(body[1],b[1]) for other,b in boxes.items()):
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        mapping = [[i for i,q in enumerate(measured['contacts']) if math.dist(points[r],q) <= 4] for r in refs]
        if any(len(v) != 1 for v in mapping) or mapping[0] == mapping[1]:
            continue
        axis = measured['axis']
        for ref,matches in zip(refs,mapping):
            name = output['pins'][cid]['pin_'+ref[len(cid)+1:]].get('pinname','')
            if str(name).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:
                continue
            point = points[ref]
            contact = measured['contacts'][matches[0]]
            face = measured['faces'][matches[0]]
            normal = np.zeros(2,dtype=int)
            normal[axis] = 1 if contact[axis] > face[axis] else -1
            if math.dist(face,contact) < 6:
                continue
            prefix = np.rint(np.linspace(face,contact,math.ceil(math.dist(face,contact))+1)).astype(int)
            px,py = prefix.T
            if ((px < 0).any() or (py < 0).any() or (px >= rgb.shape[1]).any() or (py >= rgb.shape[0]).any()):
                continue
            interior = np.linalg.norm(prefix-np.asarray(contact),axis=1) > 3
            if not interior.any() or not red[py[interior],px[interior]].all():
                continue
            nid = owners[ref][0]
            plans = {}
            for i in tree.query_ball_point(point,32):
                onid,eid,which,corner,far = ends[i]
                delta = np.asarray(corner)-point
                if not (onid == nid and 2 <= np.dot(delta,normal) <= 32 and abs(delta[1-axis]) <= 1.5
                        and abs(corner[axis]-far[axis]) <= 1 and math.dist(corner,far) >= 12):
                    continue
                attempts += 1
                if attempts > 128:
                    return reject('path_proof_budget')
                line = [point,corner]
                if collinear_coverage(line,[e for n,_,e in edges if n == nid]) > .05:
                    continue
                samples = np.rint(np.linspace(*line,math.ceil(math.dist(*line))+1)).astype(int)
                xs,ys = samples.T
                if ((xs < 0).any() or (ys < 0).any() or (xs >= rgb.shape[1]).any() or (ys >= rgb.shape[0]).any()):
                    continue
                unique = [tuple(q) for q in samples]
                unique = [q for j,q in enumerate(unique) if j == 0 or q != unique[j-1]]
                best = current = 0
                for x,y in unique:
                    current = current+1 if green[y,x] else 0
                    best = max(best,current)
                if best < 2 or any(not green[y,x] and math.dist([x,y],contact) > 3 for x,y in unique):
                    continue
                cx,cy = map(round,corner)
                if not green[cy,cx]:
                    continue
                main_direction = np.zeros(2,dtype=int)
                main_direction[1-axis] = 1 if far[1-axis] > corner[1-axis] else -1
                main_probe = (np.asarray(corner)+8*main_direction).tolist()
                ray = np.rint(np.linspace(corner,main_probe,9)).astype(int)
                if not all(0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and green[y,x] for x,y in ray):
                    continue
                if not _one_raw_polyline(ink,[face,contact,point,corner,main_probe]):
                    continue
                if not raw_colour_connected(green,blank,[corner,main_probe]):
                    continue
                unexpected = [normal,-main_direction]
                if any(all(0 <= (x:=round(corner[0]+step*direction[0])) < rgb.shape[1]
                        and 0 <= (y:=round(corner[1]+step*direction[1])) < rgb.shape[0] and green[y,x]
                        for step in (2,3,4)) for direction in unexpected):
                    continue
                if any(((xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])).any() for b in boxes.values()):
                    continue
                if any(other != ref and project(q,line)[0] <= 2 for other,q in points.items()):
                    continue
                protected = False
                for wn,we,wire in edges:
                    hits = [*segment_hits(line,wire), *[q for q in wire if project(q,line)[0] <= 2]]
                    if any(wn != nid or math.dist(q,corner) > 2 for q in hits):
                        protected = True
                        break
                if not protected:
                    plans[tuple(corner)] = dict(component=cid,pin=ref,net=nid,segment=line,corner_edge=eid,
                        complete_body=model,body_face=face,measured_contact=contact,main_probe=main_probe,
                        consecutive_green_pixels=best)
            if len(plans) == 1:
                proposals.extend(plans.values())
    return dict(proposals=proposals,rejected=[],prediction_mutation_authorized=False)


def restore_passive_terminal_bends(output,rgb,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0 <= max_changes <= 32:
        raise ValueError('Bounded passive bend wire budget required')
    result = copy.deepcopy(output)
    report = dict(added=[],rejected=[])
    if junctions is None or max_changes == 0:
        return result,report
    plans = []
    for p in observe_passive_terminal_bends(output,rgb,origin)['proposals']:
        if any(project(j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']],p['segment'])[0] <= 2 for j in junctions):
            report['rejected'].append(dict(pin=p['pin'],reason='junction_on_bend_span'))
        else:
            plans.append(p)
    if len(plans) > max_changes:
        return result,dict(added=[],rejected=[dict(reason='change_budget')])
    for p in plans:
        edges = result['nets'][p['net']]['edges']
        key = next('edge_'+str(i) for i in range(1,len(edges)+2) if 'edge_'+str(i) not in edges)
        edges[key] = [dict(x=float(x),y=float(origin-y)) for x,y in p['segment']]
        report['added'].append(dict(**p,edge=key))
    return result,report
