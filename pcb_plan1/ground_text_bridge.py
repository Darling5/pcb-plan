"""Join a proven singleton IC tail across typed ground-art/text occlusion."""
import copy
import math
from collections import Counter

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .ground_geometry import augment_ground_symbols
from .isolated_pin_review import no_connect_cross
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def confirmed_ground_text(text):
    words=str(text.get('text','')).split()
    score=text.get('score')
    return bool(words) and all(w=='GND' for w in words) and isinstance(score,(int,float)) and not isinstance(score,bool) and math.isfinite(score) and .9<=score<=1


def recover_ground_text_bridges(output,rgb,origin,*,texts=None,junctions=None,max_merges=4):
    result=copy.deepcopy(output)
    report={'merges':[],'rejected':[]}
    if not isinstance(max_merges,int) or isinstance(max_merges,bool) or not 0<=max_merges<=4:
        raise ValueError('Bridge budget must be an integer in [0,4]')
    if texts is None or junctions is None or origin!=rgb.shape[0] or max_merges==0:
        return result,report
    labels=[t for t in texts if confirmed_ground_text(t)]
    if not labels:return result,report
    components=output['components']
    members={nid:parse_hypergraph(n['hyperGraph'],components) for nid,n in output['nets'].items()}
    counts=Counter(r for refs in members.values() for r in refs)
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for cid,c in components.items()}
    points={cid+'.'+k.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for cid,group in output['pins'].items() for k,p in group.items()}
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in e]) for nid,n in output['nets'].items() for eid,e in n['edges'].items()]
    red=_red_mask(rgb);pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    blue=(pixels[:,:,2]>pixels[:,:,0]+25)&(pixels[:,:,2]>pixels[:,:,1]+25)
    ground_models=augment_ground_symbols(rgb,[])
    grounds=[]
    for cid,c in components.items():
        if c['type']!='gnd':continue
        for model in ground_models:
            if (max(abs(a-b) for a,b in zip(boxes[cid],model.get('output_bbox',model['bbox'])))<=3
                    and any(math.dist(p,model['power_tip'])<=3 for r,p in points.items() if split_ref(r,components)[0]==cid)):
                grounds.append((cid,boxes[cid]))
                break
    plans=[]
    for source,refs in members.items():
        if len(refs)!=1 or len(output['nets'][source]['edges'])!=1 or counts[refs[0]]!=1:continue
        ref=refs[0];resolved=split_ref(ref,components)
        if resolved is None or ref not in points:continue
        cid,number=resolved
        if components[cid]['type']!='box':continue
        pin=output['pins'][cid]['pin_'+number]
        if str(pin.get('pinname','')).upper().replace(' ','') in {'','NC','N/C','DNC','NO_CONNECT'}:continue
        point=points[ref];face=body_end(point,boxes[cid])
        if face is None or no_connect_cross(rgb,point,reject_ambiguous=True) is not None:continue
        slots=[s for s in lead_slots({'bbox':boxes[cid]},red,require_complete=True) if math.dist(s['point'],point)<=3]
        if len(slots)!=1 or any(r!=ref and r.startswith(cid+'.') and math.dist(p,slots[0]['point'])<=3 for r,p in points.items()):continue
        support=colour_support(red,green,[face,point])
        if support['red_support'] is None or support['red_support']<.5 or not raw_colour_connected(red,green,[face,point]):continue
        source_eid,raw=next(iter(output['nets'][source]['edges'].items()))
        line=[[p['x'],origin-p['y']] for p in raw]
        near,tip=sorted(line,key=lambda p:math.dist(point,p))
        if math.dist(point,near)>2:continue
        axis=0 if abs(near[1]-tip[1])<=1 and abs(near[0]-tip[0])>=3 else 1 if abs(near[0]-tip[0])<=1 and abs(near[1]-tip[1])>=3 else None
        if axis is None:continue
        direction=1 if tip[axis]>near[axis] else -1
        choices=[]
        for target,teid,tline in edges:
            if target==source or not members[target]:continue
            start,end=sorted(tline,key=lambda p:p[axis]*direction)
            gap=(start[axis]-tip[axis])*direction
            if not 2<gap<=2*math.dist(face,point) or max(abs(p[1-axis]-tip[1-axis]) for p in tline)>1:continue
            segment=[tip,start];merged=[near,end]
            if raw_colour_connected(red,green,segment) or not raw_colour_connected(red|blue,green,segment):continue
            samples=np.linspace(tip,start,math.ceil(math.dist(tip,start))+1)
            roles=[];valid=True
            for x,y in samples:
                x,y=round(x),round(y)
                if not 1<=x<rgb.shape[1]-1 or not 1<=y<rgb.shape[0]-1:valid=False;break
                patch=(slice(y-1,y+2),x) if axis==0 else (y,slice(x-1,x+2))
                role='green' if green[patch].any() else 'red' if red[patch].any() else 'blue' if blue[patch].any() else 'unknown'
                roles.append((role,[x,y]))
            if not valid or not roles or sum(r=='green' for r,_ in roles)<.8*len(roles):continue
            red_points=[p for r,p in roles if r=='red'];blue_points=[p for r,p in roles if r=='blue']
            if not red_points or not blue_points or any(r=='unknown' for r,_ in roles):continue
            owned=[g for g,b in grounds if all(b[0]-1<=p[0]<=b[2]+1 and b[1]-1<=p[1]<=b[3]+1 for p in red_points)]
            if len(owned)!=1:continue
            if not all(any(t['bbox'][0]<=p[0]<=t['bbox'][2] and t['bbox'][1]<=p[1]<=t['bbox'][3] for t in labels) for p in blue_points):continue
            if any(cc!=owned[0] and b[0]<=max(tip[0],start[0]) and b[2]>=min(tip[0],start[0]) and b[1]<=max(tip[1],start[1]) and b[3]>=min(tip[1],start[1]) for cc,b in boxes.items()):continue
            interior=lambda p:project(p,merged)[0]<=2 and min(math.dist(p,q) for q in merged)>2
            if any(interior(p) for p in points.values()):continue
            nodes=[j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']] for j in junctions]
            if any(interior(p) for p in nodes):continue
            if any(any(interior(p) for p in [*other,*segment_hits(merged,other)])
                   for nid,eid,other in edges if (nid,eid) not in {(source,source_eid),(target,teid)}):continue
            if not raw_colour_connected(red|blue,green,merged):continue
            choices.append(dict(source_net=source,target_net=target,pin=ref,source_edge=source_eid,target_edge=teid,
                                gap=segment,merged_segment=merged,ground_art=owned[0],lead_support=support))
        if len(choices)==1:plans.append(choices[0])
    if len(plans)>max_merges:
        report['rejected'].append({'reason':'merge_budget_exceeded'});return result,report
    sources={p['source_net'] for p in plans};target_edges=Counter((p['target_net'],p['target_edge']) for p in plans)
    for plan in plans:
        if plan['target_net'] in sources or target_edges[(plan['target_net'],plan['target_edge'])]!=1:
            report['rejected'].append({**plan,'reason':'competing_transaction'});continue
        net=result['nets'][plan['target_net']]
        refs=parse_hypergraph(net['hyperGraph'],components)
        net['hyperGraph']='('+','.join([*refs,plan['pin']])+')'
        net['edges'][plan['target_edge']]=[{'x':x,'y':origin-y} for x,y in plan['merged_segment']]
        del result['nets'][plan['source_net']]
        report['merges'].append(plan)
    return result,report
