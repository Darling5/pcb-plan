"""Observe direct R/T-power contacts; retain pins and electrical membership.

A compact colour mark inside one thin source stem is not sufficient alone.
Complete independent bodies, both resistor leads, unique existing ownership,
and an unbranched source path are mandatory. No reference annotations are read.
"""
import copy
import math
from collections import defaultdict

import numpy as np

from .direct_contact_review import _rectangular_body_supported, red_lead_to_body, body_end
from .power import _red_mask, voltage_body_candidates
from .edarace_bridge import parse_hypergraph
from .topology import project, segment_hits
from .passive_terminal_bend_wires import _one_raw_polyline

def _observe_stems(o, rgb):
 h=len(rgb);boxes={cid:[c['bbox'][0],h-c['bbox'][3],c['bbox'][2],h-c['bbox'][1]] for cid,c in o['components'].items()};points={cid+'.'+k.removeprefix('pin_'):[p['point']['x'],h-p['point']['y']] for cid,g in o['pins'].items() for k,p in g.items()};owners=defaultdict(list)
 if len(points)>8192:return []
 for nid,n in o['nets'].items():
  for ref in parse_hypergraph(n['hyperGraph'],o['components']):owners[ref].append(nid)
 red=_red_mask(rgb);p=rgb.astype(np.int16);green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25);ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25);voltage=voltage_body_candidates(rgb,allow_bar_join_flare=True);proposals=[]
 for cid,c in o['components'].items():
  if c['type']!='r' or len(o['pins'].get(cid,{}))!=2 or not _rectangular_body_supported(red,boxes[cid]):continue
  box=boxes[cid];axis=0 if box[2]-box[0]>box[3]-box[1] else 1;cross=1-axis
  for ref,q in [(r,q) for r,q in points.items() if r.startswith(cid+'.')]:
   if len(owners[ref])!=1 or not red_lead_to_body(red,q,box):continue
   nid=owners[ref][0];targets=[(other,points[other+'.1']) for other,c in o['components'].items() if c['type']=='v' and other+'.1' in points and owners[other+'.1']==[nid] and math.dist(q,points[other+'.1'])<=4]
   if len(targets)!=1:continue
   other,target=targets[0];bodies=[v for v in voltage if max(abs(x-y) for x,y in zip(v['bbox'],boxes[other]))<=3]
   if len(bodies)!=1:continue
   v=bodies[0]
   if (axis==1 and v['rotation'] not in (0,2)) or (axis==0 and v['rotation'] not in (1,3)):continue
   sign=1 if target[axis]>(box[axis]+box[axis+2])/2 else -1
   face=box[axis+2]-1 if sign>0 else box[axis];bar=v['bbox'][axis+2]-1 if sign>0 else v['bbox'][axis]
   if not 12<=sign*(bar-face)<=90:continue
   centre=(box[cross]+box[cross+2]-1)/2
   if abs(q[cross]-centre)>2 or abs(target[cross]-centre)>2:continue
   seq=[];green_pixels=[];valid=True
   for k in range(round(face)+4*sign,round(bar)-3*sign,sign):
    lo=max(0,round(centre)-4);hi=min(rgb.shape[1-cross],round(centre)+5)
    occupied=ink[k,lo:hi] if axis==1 else ink[lo:hi,k];xs=np.flatnonzero(occupied)+lo
    if not 1<=len(xs)<=5 or np.any(np.diff(xs)!=1) or abs(float(np.median(xs))-centre)>1:valid=False;break
    seq.append([k,float(np.median(xs)),len(xs)])
    gs=np.flatnonzero(green[k,lo:hi] if axis==1 else green[lo:hi,k])+lo
    green_pixels.extend([[int(x),k] if axis==1 else [k,int(x)] for x in gs])
   if not valid or not green_pixels:continue
   gp=np.array(green_pixels);extent=gp.max(axis=0)-gp.min(axis=0)+1
   # A small isolated mark bounded by one observed stem width, no green arm.
   width=max(s[2] for s in seq)
   if max(extent)>width or len(green_pixels)>width*width:continue
   gl,gt=gp.min(axis=0)-2;gr,gb=gp.max(axis=0)+3
   if gl<0 or gt<0 or gr>rgb.shape[1] or gb>rgb.shape[0]:continue
   if green[gt:gb,gl:gr].sum()!=len(green_pixels):continue
   options=[]
   for eid,e in o['nets'][nid]['edges'].items():
    line=[[p['x'],h-p['y']] for p in e]
    if math.dist(*line)<=6 and min(max(math.dist(line[0],q),math.dist(line[1],target)),max(math.dist(line[1],q),math.dist(line[0],target)))<=2 and all(project(v,line)[0]<=2 for v in green_pixels):options.append(eid)
   if len(options)==1:proposals.append(dict(component=cid,pin=ref,power=other,power_pin=other+'.1',net=nid,edge=options[0],green_pixels=green_pixels,stem_width=width,source_body=v,stem_rows=seq))
 return proposals


def observe_direct_resistor_power_stems(output, rgb, origin):
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or origin != rgb.shape[0]
            or rgb.shape[0]*rgb.shape[1] > 16_000_000):
        return dict(proposals=[], rejected=['image_context_budget'])
    if (sum(len(g) for g in output['pins'].values()) > 8192
            or sum(len(n['edges']) for n in output['nets'].values()) > 8192):
        return dict(proposals=[], rejected=['geometry_budget'])
    plans = []
    points = {cid+'.'+key.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
              for cid,g in output['pins'].items() for key,p in g.items()}
    boxes = {cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
             for cid,c in output['components'].items()}
    pixels = rgb.astype(np.int16)
    ink = ((np.maximum(pixels[:,:,0],pixels[:,:,1]) > pixels[:,:,2]+25)
           & (pixels.max(axis=2)-pixels.min(axis=2)>25))
    red = _red_mask(rgb)
    for plan in _observe_stems(output,rgb):
        cid,other = plan['component'],plan['power']
        refs = parse_hypergraph(output['nets'][plan['net']]['hyperGraph'],output['components'])
        if set(refs) != {plan['pin'],plan['power_pin']}:
            continue
        if any(str(p.get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}
               for owner in (cid,other) for p in output['pins'][owner].values()):
            continue
        if not all(red_lead_to_body(red,points[cid+'.'+k.removeprefix('pin_')],boxes[cid])
                   for k in output['pins'][cid]):
            continue
        peer_paths = []
        for key in output['pins'][cid]:
            point = points[cid+'.'+key.removeprefix('pin_')]
            endpoint = body_end(point,boxes[cid])
            peer_paths.append(endpoint is not None and _one_raw_polyline(ink,[endpoint,point]))
        if not all(peer_paths):
            continue
        box = boxes[cid]
        axis = 0 if box[2]-box[0] > box[3]-box[1] else 1
        cross = 1-axis
        q,target = points[plan['pin']],points[plan['power_pin']]
        sign = 1 if target[axis] > (box[axis]+box[axis+2])/2 else -1
        expected_rotation = (2 if sign>0 else 0) if axis==1 else (1 if sign>0 else 3)
        if plan['source_body']['rotation'] != expected_rotation:
            continue
        face = list(q)
        face[axis] = box[axis+2]-1 if sign>0 else box[axis]
        bar = list(target)
        bar[axis] = plan['source_body']['bbox'][axis+2]-1 if sign>0 else plan['source_body']['bbox'][axis]
        if not _one_raw_polyline(ink,[face,q,target,bar]):
            continue
        interval = [q,target]
        if any(ref not in {plan['pin'],plan['power_pin']} and project(p,interval)[0]<=3
               for ref,p in points.items()):
            continue
        if any(owner not in {cid,other} and
               min(box[2],b[2])>max(box[0],b[0]) and min(box[3],b[3])>max(box[1],b[1])
               for owner,b in boxes.items()):
            continue
        protected = False
        for owner,b in boxes.items():
            if owner in {cid,other}:
                continue
            corners = [[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]]
            if (any(b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3] for p in interval)
                    or any(segment_hits(interval,[corners[i],corners[(i+1)%4]]) for i in range(4))):
                protected = True
        for nid,net in output['nets'].items():
            for eid,edge in net['edges'].items():
                if (nid,eid)==(plan['net'],plan['edge']):
                    continue
                line = [[p['x'],origin-p['y']] for p in edge]
                if segment_hits(interval,line) or any(project(p,interval)[0]<=2 for p in line):
                    protected = True
        if not protected:
            plans.append(dict(**plan,source_face=face,source_bar=bar))
    return dict(proposals=plans,rejected=[],prediction_mutation_authorized=False)


def suppress_direct_resistor_power_stems(output,rgb,origin,*,junctions=None,max_changes=8):
    if type(max_changes) is not int or not 0<=max_changes<=16:
        raise ValueError('Bounded direct resistor/power stem budget required')
    result = copy.deepcopy(output)
    report = dict(changes=[],rejected=[])
    if junctions is None or max_changes==0:
        return result,report
    plans=[]
    for plan in observe_direct_resistor_power_stems(output,rgb,origin)['proposals']:
        line = [plan['source_face'],plan['source_bar']]
        if any(project(j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']],line)[0]<=3
               for j in junctions):
            report['rejected'].append(dict(component=plan['component'],reason='junction_on_shared_stem'))
        else:
            plans.append(plan)
    if len(plans)>max_changes:
        return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    for plan in plans:
        del result['nets'][plan['net']]['edges'][plan['edge']]
        report['changes'].append(plan)
    return result,report
