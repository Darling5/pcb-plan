"""Recover existing power identities only from joint body, text and contact proof."""
import copy
import math
import re
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import _red_mask, voltage_body_candidates, fit_voltage_symbol_body
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import raw_colour_connected
from .topology import project


def inspect(rgb, junctions, output=None):
    red = _red_mask(rgb)
    pixels = rgb.astype('int16')
    green = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25)
    radii = cv2.distanceTransform(red.astype('uint8'), cv2.DIST_L2, 5)
    view = rgb.copy()
    nodes, seeds = [], []
    for node in junctions:
        if node.get('connected') is True:
            point = node['point']
            seeds.append(([point['x'], point['y']] if isinstance(point, dict) else point,
                          'explicit_connected_node'))
    for net in (output or {}).get('nets', {}).values():
        for edge in net.get('edges', {}).values():
            for endpoint in edge:
                x, y = round(endpoint['x']), round(rgb.shape[0]-endpoint['y'])
                if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and radii[y, x] >= 3:
                    seeds.append(([x, y], 'existing_edge_endpoint_no_join_authority'))
    for point, source in seeds:
        proof = attached_junction_centre(red, green, point, radii=radii)
        if proof is None or (source == 'explicit_connected_node' and math.dist(point, proof['point']) > 2):
            continue
        if any(math.dist(proof['point'], old['point']) <= 2 for old in nodes):
            continue
        proof['seed_source'] = source
        x, y = proof['point']
        radius = math.ceil(proof['core_radius']) + 1
        left, top = max(0, round(x)-radius), max(0, round(y)-radius)
        right, bottom = min(rgb.shape[1], round(x)+radius+1), min(rgb.shape[0], round(y)+radius+1)
        yy, xx = np.mgrid[top:bottom, left:right]
        mask = ((xx-x)**2 + (yy-y)**2 <= radius**2) & red[top:bottom, left:right].astype(bool)
        view[top:bottom, left:right][mask] = 255
        nodes.append(proof)
    before = voltage_body_candidates(rgb)
    separated = voltage_body_candidates(view)
    bodies = [b for b in separated if not any(
        b['rotation'] == old['rotation'] and max(abs(a-c) for a,c in zip(b['bbox'], old['bbox'])) <= 2
        for old in before)]
    return dict(verified_nodes=nodes, new_body_candidates=bodies, all_body_candidates=separated,
                original_body_count=len(before), electrical_repair_authorized=False)


def recover_node_attached_power(output, rgb, origin, reader, *, junctions=None, max_new=4):
    result = copy.deepcopy(output)
    report = {'added': [], 'rejected': [], 'views': 0}
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 0 <= max_new <= 4:
        raise ValueError('Power recovery budget must be an integer in [0,4]')
    if junctions is None or not callable(reader) or max_new == 0:
        return result, report
    if origin != rgb.shape[0]:
        report['rejected'].append({'reason':'unsupported_coordinate_origin'})
        return result, report
    # An existing exact power value is the identity vocabulary, not an answer lookup.
    identities = {c.get('value') for c in output['components'].values() if c['type'] == 'v'
                  and isinstance(c.get('value'), str) and re.fullmatch(r'V[A-Z0-9_+.-]{1,15}', c['value'])}
    if not identities:
        return result, report
    inventory = inspect(rgb, junctions, output)
    bodies = inventory['new_body_candidates']
    if len(bodies) > 16:
        report['rejected'].append({'reason': 'candidate_budget_exceeded'})
        return result, report
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid,c in output['components'].items()}
    overlap = lambda a,b: min(a[2],b[2]) > max(a[0],b[0]) and min(a[3],b[3]) > max(a[1],b[1])
    edges = {nid: [[[p['x'], origin-p['y']] for p in e] for e in n['edges'].values()]
             for nid,n in output['nets'].items() if parse_hypergraph(n['hyperGraph'], output['components'])}
    barriers = [j['point'] if not isinstance(j['point'], dict) else [j['point']['x'],j['point']['y']]
                for j in junctions if j.get('connected') is False]
    red = _red_mask(rgb)
    green = (rgb[:,:,1].astype('int16') > rgb[:,:,0].astype('int16')+25) & (rgb[:,:,1].astype('int16') > rgb[:,:,2].astype('int16')+25)
    plans, views = [], []
    for body in bodies:
        a,b,c,d = body['bbox']
        if body['rotation'] not in (0,2) or any(overlap(body['bbox'], box) for box in boxes.values()):
            continue
        if fit_voltage_symbol_body(rgb, body['bbox'], blocked_boxes=list(boxes.values()),
                                   candidates=inventory['all_body_candidates']) is None:
            continue
        # The retained stem must run straight into one verified circular core.
        row = b if body['rotation'] == 2 else d-1
        xs = np.flatnonzero(red[row,a:c])
        if not len(xs):
            continue
        tip = [float(a+xs.mean()), float(row)]
        dy = -1 if body['rotation'] == 2 else 1
        nodes = [n for n in inventory['verified_nodes'] if abs(n['point'][0]-tip[0]) <= 2
                 and 0 < (n['point'][1]-tip[1])*dy <= math.ceil(n['core_radius'])+2]
        if len(nodes) != 1:
            continue
        node = nodes[0]
        point = node['point']
        if (any(project(q, [tip,point])[0] <= 2 for q in barriers) or
                not raw_colour_connected(red, np.zeros_like(red), [tip,point])):
            continue
        # Ownership is contact with the measured disk, not distance to its centre.
        targets = [nid for nid, lines in edges.items()
                   if any(project(point,line)[0] <= node['core_radius'] for line in lines)]
        if len(targets) != 1:
            continue
        outlet = False
        for line in edges[targets[0]]:
            distance, t, _ = project(point,line)
            length = math.dist(*line)
            if distance > node['core_radius'] or length == 0:
                continue
            for sign in (-1,1):
                u = t+sign*(math.ceil(node['core_radius'])+3)/length
                if not 0 <= u <= 1:
                    continue
                q = [line[0][k]+u*(line[1][k]-line[0][k]) for k in (0,1)]
                x,y = map(round,q)
                if (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and green[y,x]
                        and raw_colour_connected(red,green,[point,q])):
                    outlet = True
        if not outlet:
            continue
        span = max(c-a,d-b)
        left,right = max(0,a-span//2),min(rgb.shape[1],c+span//2)
        top,bottom = (max(0,b-span),b) if body['rotation'] == 0 else (d,min(rgb.shape[0],d+span))
        if bottom <= top:
            continue
        text_box = [left,top,right,bottom]
        if any(output['components'][cid]['type'] not in {'v','gnd'} and overlap(text_box,box)
               for cid,box in boxes.items()):
            report['rejected'].append({'reason':'text_crop_overlaps_component','body':body,'text_bbox':text_box})
            continue
        crop = rgb[top:bottom,left:right]
        gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
        mono = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        views.extend(cv2.resize(v,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
                     for v in (crop,cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB)))
        plans.append(dict(body=body,node=node,tip=tip,target_net=targets[0],text_bbox=[left,top,right,bottom]))
    if not plans:
        return result, report
    report['views'] = len(views)
    try:
        readings = reader(views)
        if not isinstance(readings,list) or len(readings) != len(views):
            raise ValueError('Power recognition length mismatch')
        accepted = []
        for i,plan in enumerate(plans):
            pair = readings[2*i:2*i+2]
            valid = all(isinstance(r,dict) and r.get('text') in identities and
                        isinstance(r.get('score'),(int,float)) and not isinstance(r['score'],bool) and
                        math.isfinite(r['score']) and .9 <= r['score'] <= 1 for r in pair)
            if valid and pair[0]['text'] == pair[1]['text']:
                accepted.append({**plan,'label':pair[0]['text'],'readings':pair})
            else:
                report['rejected'].append({**plan,'reason':'unconfirmed_text_identity','readings':pair})
    except Exception as error:
        report['rejected'].append({'reason':'reader_failed','detail':str(error)})
        return result,report
    if len(accepted) > max_new:
        report['rejected'].append({'reason':'addition_budget_exceeded'})
        return result,report
    node_counts = Counter(tuple(p['node']['point']) for p in accepted)
    for plan in accepted:
        if node_counts[tuple(plan['node']['point'])] != 1:
            report['rejected'].append({**plan,'reason':'competing_node_bodies'})
            continue
        index = 10001
        while '\u2205'+str(index) in result['components']:
            index += 1
        cid = '\u2205'+str(index)
        a,b,c,d = plan['body']['bbox']
        x,y = plan['node']['point']
        result['components'][cid] = {'Name':cid,'name':cid,'type':'v','value':plan['label'],
                                     'bbox':[a,origin-d,c,origin-b]}
        result['pins'][cid] = {'pin_1':{'pinname':'Pin1','point':{'x':x,'y':origin-y}}}
        net = result['nets'][plan['target_net']]
        refs = parse_hypergraph(net['hyperGraph'],result['components'])
        net['hyperGraph'] = '('+','.join([*refs,cid+'.1'])+')'
        report['added'].append({'component':cid,**plan})
    return result,report
