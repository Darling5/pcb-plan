"""Resolve empty IC/GND singleton nets at one model-verified red contact."""
import copy
import math
from collections import Counter

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .green_wire_layer import observed_red_cores
from .ground_geometry import augment_ground_symbols
from .isolated_pin_review import no_connect_cross
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .symbol_ownership import enclosure_evidence
from .topology import project, segment_hits


def recover_shared_ground_terminals(output,rgb,origin,*,junctions=None,max_changes=4):
    result=copy.deepcopy(output)
    report={'changes':[],'rejected':[]}
    if not isinstance(max_changes,int) or isinstance(max_changes,bool) or not 0<=max_changes<=4:
        raise ValueError('Shared terminal budget must be an integer in [0,4]')
    if junctions is None or origin!=rgb.shape[0] or max_changes==0:return result,report
    components=output['components']
    members={nid:parse_hypergraph(n['hyperGraph'],components) for nid,n in output['nets'].items()}
    counts=Counter(r for refs in members.values() for r in refs)
    owners={refs[0]:nid for nid,refs in members.items() if len(refs)==1 and not output['nets'][nid]['edges'] and counts[refs[0]]==1}
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for cid,c in components.items()}
    cores=observed_red_cores(rgb,[b for cid,b in boxes.items() if components[cid]['type']=='box'])
    points={cid+'.'+k.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for cid,group in output['pins'].items() for k,p in group.items()}
    models=augment_ground_symbols(rgb,[]);grounds=[]
    for ref,target in owners.items():
        resolved=split_ref(ref,components)
        if resolved is None or ref not in points:continue
        cid,_=resolved
        if components[cid]['type']!='gnd':continue
        try:
            if enclosure_evidence(rgb,boxes[cid]):continue
        except ValueError:
            continue
        matches=[m for m in models if max(abs(a-b) for a,b in zip(boxes[cid],m.get('output_bbox',m['bbox'])))<=3 and math.dist(points[ref],m['power_tip'])<=1]
        if matches:grounds.append(dict(ref=ref,net=target,component=cid,point=points[ref],box=boxes[cid]))
    red=_red_mask(rgb);blank=np.zeros_like(red)
    nodes=[j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']] for j in junctions]
    edges=[[[p['x'],origin-p['y']] for p in e] for n in output['nets'].values() for e in n['edges'].values()]
    plans=[]
    for ref,source in owners.items():
        resolved=split_ref(ref,components)
        if resolved is None or ref not in points:continue
        cid,number=resolved
        if components[cid]['type']!='box' or boxes[cid] not in cores:continue
        pin=output['pins'][cid]['pin_'+number]
        if str(pin.get('pinname','')).upper().strip() not in {'GND','AGND','DGND','PGND','VSS'}:continue
        old=points[ref];face=body_end(old,boxes[cid])
        if face is None or no_connect_cross(rgb,old,reject_ambiguous=True) is not None:continue
        candidates=[]
        for g in grounds:
            contact=g['point'];a,b,c,d=g['box']
            directions=[v for condition,v in (
                (contact[0]<a and b<=contact[1]<=d,(1,0,a)),(contact[0]>c and b<=contact[1]<=d,(-1,0,c)),
                (contact[1]<b and a<=contact[0]<=c,(0,1,b)),(contact[1]>d and a<=contact[0]<=c,(0,-1,d))) if condition]
            if len(directions)!=1:continue
            dx,dy,wall=directions[0];axis=0 if dx else 1;direction=dx or dy
            along=lambda p:(p[axis]-contact[axis])*direction
            across=lambda p:abs((p[0]-contact[0])*dy-(p[1]-contact[1])*dx)
            stem=(wall-contact[axis])*direction
            if across(face)>1 or across(old)>1 or along(face)>=-1 or not -1<=along(old)<=stem:continue
            if math.dist(old,contact)>stem or stem<=0:continue
            if not raw_colour_connected(red,blank,[face,contact]):continue
            support=colour_support(red,blank,[face,contact])
            if support['red_support'] is None or support['red_support']<.9:continue
            extent=[face,list(old) if along(old)>0 else contact]
            if any(r not in {ref,g['ref']} and project(p,extent)[0]<=2 for r,p in points.items()):continue
            if any(project(p,extent)[0]<=2 for p in nodes):continue
            if any(segment_hits(extent,e) or any(project(p,extent)[0]<=2 for p in e) for e in edges):continue
            candidates.append(dict(component=cid,pin=ref,number=number,source_net=source,target_net=g['net'],ground_ref=g['ref'],
                                   before=list(old),after=list(contact),ground_box=g['box'],body_face=face,support=support))
        if len(candidates)==1:plans.append(candidates[0])
    if len(plans)>max_changes:
        report['rejected'].append({'reason':'shared_terminal_budget_exceeded'});return result,report
    target_counts=Counter(p['target_net'] for p in plans)
    for p in plans:
        if target_counts[p['target_net']]!=1:
            report['rejected'].append({**p,'reason':'competing_ground_terminal'});continue
        pin=result['pins'][p['component']]['pin_'+p['number']]
        pin['point']={'x':p['after'][0],'y':origin-p['after'][1]}
        net=result['nets'][p['target_net']]
        net['hyperGraph']='('+','.join([*parse_hypergraph(net['hyperGraph'],components),p['pin']])+')'
        del result['nets'][p['source_net']]
        report['changes'].append(p)
    return result,report
