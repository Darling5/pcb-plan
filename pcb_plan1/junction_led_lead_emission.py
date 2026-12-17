"""Suppress only owned hollow-LED leads ending in independently measured nodes."""
import copy
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph
from .hollow_led_geometry import hollow_led_body
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def suppress_junction_led_leads(output,rgb,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0<=max_changes<=32:
        raise ValueError('Bounded LED lead emission budget required')
    result=copy.deepcopy(output);report=dict(changes=[],rejected=[])
    if junctions is None or origin!=rgb.shape[0] or max_changes==0 or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return result,report
    leds=[cid for cid,c in output['components'].items() if c['type']=='led']
    if len(leds)>64:return result,dict(changes=[],rejected=[dict(reason='led_inventory_budget')])
    points={cid+'.'+key.removeprefix('pin_'):[pin['point']['x'],origin-pin['point']['y']]
            for cid,g in output['pins'].items() for key,pin in g.items()}
    members={nid:parse_hypergraph(net['hyperGraph'],output['components']) for nid,net in output['nets'].items()}
    counts=Counter(ref for refs in members.values() for ref in refs)
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in edge])
           for nid,net in output['nets'].items() for eid,edge in net['edges'].items()]
    if len(points)>8192 or len(edges)>8192:
        return result,dict(changes=[],rejected=[dict(reason='geometry_inventory_budget')])
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
           for cid,c in output['components'].items()}
    red=_red_mask(rgb);p=rgb.astype(np.int16)
    green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25)
    ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    blank=np.zeros_like(red);plans=[]
    for cid in leds:
        group=output['pins'].get(cid,{})
        if len(group)!=2 or max(boxes[cid][2]-boxes[cid][0],boxes[cid][3]-boxes[cid][1])>160:continue
        refs=[cid+'.'+key.removeprefix('pin_') for key in group]
        if any(counts[ref]!=1 for ref in refs):continue
        if any(str(pin.get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'} for pin in group.values()):continue
        model=hollow_led_body(rgb,boxes[cid],owned_center=np.mean([points[ref] for ref in refs],axis=0).tolist(),
                              junction_terminal_contacts=True)
        if model is None:continue
        a,b,c,d=model['body_bbox'];core=[a,b,c,d]
        if any(other!=cid and min(c,v[2])>max(a,v[0]) and min(d,v[3])>max(b,v[1]) for other,v in boxes.items()):continue
        candidates={ref:[key for key,pin in model['pins'].items() if math.dist(points[ref],pin['point'])<=3] for ref in refs}
        if any(len(v)!=1 for v in candidates.values()) or len({v[0] for v in candidates.values()})!=2:continue
        for ref in refs:
            pin=model['pins'][candidates[ref][0]];proof=pin.get('junction_terminal_evidence')
            if not proof or not proof['accepted']:continue
            node=proof['point'];body=pin['body_point'];radius=math.ceil(proof['junction']['core_radius'])+2
            nid=next(nid for nid,values in members.items() if ref in values)
            inside=lambda q:a<=q[0]<=c and b<=q[1]<=d
            for onid,eid,line in edges:
                if onid!=nid or min(math.dist(q,node) for q in line)>3:continue
                other=max(line,key=lambda q:math.dist(q,node))
                if not (inside(other) or math.dist(other,body)<=3):continue
                samples=np.linspace(*line,math.ceil(math.dist(*line))+1)
                if any(not inside(q) and math.dist(q,node)>radius and
                       not (project(q,[body,node])[0]<=2 and 0<=project(q,[body,node])[1]<=1) for q in samples):continue
                support=colour_support(red,green,line)['red_support']
                if support is None or support<.9:continue
                outlets=[]
                for wn,we,wire in edges:
                    if wn!=nid or we==eid or project(node,wire)[0]>3:continue
                    for end in wire:
                        length=math.dist(end,node)
                        if length<radius+3:continue
                        q=[node[i]+(end[i]-node[i])*(radius+3)/length for i in (0,1)];x,y=map(round,q)
                        if (1<=x<rgb.shape[1]-1 and 1<=y<rgb.shape[0]-1 and green[y-1:y+2,x-1:x+2].any()
                                and raw_colour_connected(ink,blank,[node,q])):
                            outlets.append(dict(net=wn,edge=we,green_point=q));break
                if not outlets:continue
                if any(owner!=ref and project(q,line)[0]<=2 for owner,q in points.items()):
                    report['rejected'].append(dict(component=cid,edge=eid,reason='foreign_terminal_on_lead'));continue
                protected=False
                for j in junctions:
                    q=j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]
                    if project(q,line)[0]<=2 and (j.get('connected') is not True or not (inside(q) or math.dist(q,node)<=radius)):
                        protected=True;break
                for wn,we,wire in edges:
                    if (wn,we)==(nid,eid):continue
                    contacts=[*segment_hits(line,wire),*[q for q in wire if project(q,line)[0]<=2]]
                    if any(wn!=nid or not (inside(q) or math.dist(q,node)<=radius) for q in contacts):
                        protected=True;break
                if protected:
                    report['rejected'].append(dict(component=cid,edge=eid,reason='branch_or_unknown_node'));continue
                plans.append(dict(component=cid,pin=ref,net=nid,edge=eid,before=line,
                                  model_core=core,node_terminal_proof=proof,retained_green_outlets=outlets))
    if len(plans)>max_changes:return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    claims=Counter((p['net'],p['edge']) for p in plans)
    for p in plans:
        if claims[(p['net'],p['edge'])]!=1:continue
        del result['nets'][p['net']]['edges'][p['edge']];report['changes'].append(p)
    return result,report
