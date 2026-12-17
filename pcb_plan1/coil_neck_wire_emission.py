"""Emit complete-model coil necks into already owned filled junctions."""
import copy
import math
from collections import Counter,defaultdict

import numpy as np

from .coil_contact_geometry import coil_contact_models
from .edarace_bridge import parse_hypergraph
from .isolated_pin_review import no_connect_cross
from .short_wire_review import raw_colour_connected
from .topology import project,segment_hits


def restore_owned_coil_neck_wires(output,rgb,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0<=max_changes<=32:
        raise ValueError('Bounded coil neck emission budget required')
    result=copy.deepcopy(output);report=dict(added=[],rejected=[])
    if junctions is None or origin!=rgb.shape[0] or max_changes==0 or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return result,report
    coils=[cid for cid,c in output['components'].items() if c.get('type')=='l' and len(output['pins'].get(cid,{}))==2]
    if not coils:return result,report
    if len(coils)>64:return result,dict(added=[],rejected=[dict(reason='coil_inventory_budget')])
    points={cid+'.'+k.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for cid,g in output['pins'].items() for k,p in g.items()}
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in edge])
           for nid,n in output['nets'].items() for eid,edge in n['edges'].items()]
    if len(points)>8192 or len(edges)>8192:return result,dict(added=[],rejected=[dict(reason='geometry_budget')])
    owners=defaultdict(list)
    for nid,n in output['nets'].items():
        for ref in parse_hypergraph(n['hyperGraph'],output['components']):owners[ref].append(nid)
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
           for cid,c in output['components'].items()}
    models=[m for m in coil_contact_models(rgb,nearest_terminal_contact=True,complete_arc_profile=True,
             axial_terminal_contact=True,junction_neck_contacts=True) if m.get('junction_neck_evidence')]
    if len(models)>128:return result,dict(added=[],rejected=[dict(reason='model_budget')])
    matches={cid:[i for i,m in enumerate(models)
                  if m['bbox'][0]<=(boxes[cid][0]+boxes[cid][2])/2<=m['bbox'][2]
                  and m['bbox'][1]<=(boxes[cid][1]+boxes[cid][3])/2<=m['bbox'][3]] for cid in coils}
    claims=Counter(i for choices in matches.values() for i in choices)
    pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    chromatic=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
    blank=np.zeros_like(green);plans=[]
    for cid,choices in matches.items():
        if len(choices)!=1 or claims[choices[0]]!=1:continue
        model=models[choices[0]];a,b,c,d=model['bbox']
        if any(other!=cid and min(c,bx[2])>max(a,bx[0]) and min(d,bx[3])>max(b,bx[1]) for other,bx in boxes.items()):continue
        group=output['pins'][cid];refs=[cid+'.'+k.removeprefix('pin_') for k in group]
        if any(len(owners[ref])!=1 for ref in refs):continue
        if any(str(p.get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'} for p in group.values()):continue
        mapping=[[i for i,q in enumerate(model['contacts']) if math.dist(points[ref],q)<=3] for ref in refs]
        if any(len(v)!=1 for v in mapping) or mapping[0]==mapping[1]:continue
        for ref in refs:
            point=points[ref];neck=[n for n in model['junction_neck_evidence'] if math.dist(point,n['point'])<=3]
            if len(neck)!=1:continue
            neck=neck[0];disk=neck['junction'];centre=disk['centre'];na,nb,nc,nd=disk['bbox']
            inside=lambda p:na<=p[0]<nc and nb<=p[1]<nd
            if inside(point) or len({tuple(arm) for arm in neck['strong_green_arms']})<2:continue
            if not any(not inside(q) and project(q,[point,centre])[0]<=1 for q in neck['weak_pixels']):continue
            nid=owners[ref][0]
            if no_connect_cross(rgb,point,reject_ambiguous=True) is not None:continue
            nodes=[j for j in junctions if math.dist(j['point'] if not isinstance(j['point'],dict)
                         else [j['point']['x'],j['point']['y']],centre)<=2]
            if not nodes or any(j.get('connected') is not True for j in nodes):continue
            anchors=[p for onid,_,line in edges if onid==nid for p in line if math.dist(p,centre)<=2]
            if not anchors or any(math.dist(p,q)>1 for p in anchors for q in anchors):continue
            anchor=min(anchors,key=lambda p:math.dist(p,centre));line=[point,anchor]
            if not 0<math.dist(*line)<=24:continue
            if any(all(distance<=1 and 0<=t<=1 for distance,t,_ in [project(q,e) for q in line])
                   for _,_,e in edges):continue
            samples=np.rint(np.linspace(*line,max(3,math.ceil(math.dist(*line))*4+1))).astype(int)
            xs,ys=samples.T
            if ((xs<0).any() or (ys<0).any() or (xs>=rgb.shape[1]).any() or (ys>=rgb.shape[0]).any()
                    or not chromatic[ys,xs].all()):continue
            if not raw_colour_connected(chromatic,blank,line) or not raw_colour_connected(chromatic,blank,[neck['seed'],anchor]):continue
            if any(other!=cid and ((xs>=bx[0])&(xs<=bx[2])&(ys>=bx[1])&(ys<=bx[3])).any() for other,bx in boxes.items()):continue
            if any(other!=ref and project(q,line)[0]<=2 and not (inside(q) and owners[other]==[nid]) for other,q in points.items()):continue
            protected=False
            for j in junctions:
                q=j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]
                if project(q,line)[0]<=2 and (j.get('connected') is not True or not inside(q)):
                    protected=True;break
            arms=set();radius=math.ceil(max(nc-na,nd-nb)/2)
            for onid,eid,edge in edges:
                contacts=[*segment_hits(line,edge),*[q for q in edge if project(q,line)[0]<=2]]
                if any(onid!=nid or not inside(q) for q in contacts):protected=True;break
                if onid!=nid or project(centre,edge)[0]>2:continue
                for end in edge:
                    delta=np.asarray(end)-centre;length=float(np.linalg.norm(delta))
                    if length<radius+3:continue
                    direction=np.zeros(2,dtype=int);axis=int(np.argmax(abs(delta)));direction[axis]=1 if delta[axis]>0 else -1
                    if abs(delta[1-axis])>1 or list(direction) not in neck['strong_green_arms']:continue
                    q=(np.asarray(centre)+(radius+3)*direction).tolist();x,y=map(round,q)
                    if (0<=x<rgb.shape[1] and 0<=y<rgb.shape[0] and green[y,x]
                            and raw_colour_connected(chromatic,blank,[anchor,q])):arms.add(tuple(map(int,direction)))
            if protected or len(arms)<2:continue
            plans.append(dict(component=cid,pin=ref,net=nid,segment=line,body_model=model,
                              neck_evidence=neck,retained_green_arms=[list(v) for v in sorted(arms)]))
    if len(plans)>max_changes:return result,dict(added=[],rejected=[dict(reason='change_budget')])
    claims=Counter(tuple(sorted(tuple(q) for q in p['segment'])) for p in plans)
    for plan in plans:
        if claims[tuple(sorted(tuple(q) for q in plan['segment']))]!=1:continue
        edges_out=result['nets'][plan['net']]['edges'];index=1
        while 'edge_'+str(index) in edges_out:index+=1
        edges_out['edge_'+str(index)]=[dict(x=float(q[0]),y=float(origin-q[1])) for q in plan['segment']]
        report['added'].append(plan)
    return result,report
