"""Suppress proven polar-capacitor internal leads at direct ground contacts."""
import copy
import math
from collections import Counter

import numpy as np

from .polar_ground_contact_evidence import observe_polar_ground_contact
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def suppress_polar_ground_leads(output,rgb,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0<=max_changes<=32:
        raise ValueError('Bounded polar ground lead emission budget required')
    result=copy.deepcopy(output);report=dict(changes=[],rejected=[])
    if junctions is None or origin!=rgb.shape[0] or max_changes==0 or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return result,report
    caps=[cid for cid,c in output['components'].items() if c.get('type')=='c']
    points={cid+'.'+key.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for cid,g in output['pins'].items() for key,p in g.items()}
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in edge])
           for nid,net in output['nets'].items() for eid,edge in net['edges'].items()]
    if len(caps)>64 or len(points)>8192 or len(edges)>8192:
        return result,dict(changes=[],rejected=[dict(reason='inventory_budget')])
    grounds=[p for ref,p in points.items() if ref.rsplit('.',1)[0] in output['components']
             and output['components'][ref.rsplit('.',1)[0]].get('type')=='gnd']
    red=_red_mask(rgb);blank=np.zeros_like(red);plans=[]
    for cid in caps:
        for key in output['pins'].get(cid,{}):
            ref=cid+'.'+key.removeprefix('pin_');target=points[ref]
            if not any(math.dist(target,p)<=4 for p in grounds):continue
            proof=observe_polar_ground_contact(output,rgb,origin,ref,junctions=junctions)
            if not proof['accepted']:continue
            a,b,c,d=proof['core']['body_bbox'];body=proof['core']['body_contacts'][1]
            inside=lambda q:a<=q[0]<=c and b<=q[1]<=d
            nid=proof['net'];shared=proof['ground_pin']
            candidates=[]
            for onid,eid,line in edges:
                if onid!=nid:continue
                pairs=[(p,q) for p,q in (line,line[::-1])
                       if min(math.dist(q,target),math.dist(q,points[shared]))<=1
                       and (inside(p) or math.dist(p,body)<=3)]
                if len(pairs)!=1 or math.dist(*line)<8:continue
                contact=pairs[0][1]
                samples=np.linspace(*line,math.ceil(math.dist(*line))+1)
                if any(not inside(q) and not (project(q,[body,contact])[0]<=2
                       and 0<=project(q,[body,contact])[1]<=1) for q in samples):continue
                support=colour_support(red,blank,line)['red_support']
                if support is None or support<.9 or not raw_colour_connected(red,blank,line):continue
                if any(other not in {ref,shared} and project(p,line)[0]<=2 for other,p in points.items()):continue
                protected=False
                for j in junctions:
                    q=j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]
                    if project(q,line)[0]<=2:protected=True;break
                for wn,we,wire in edges:
                    if (wn,we)==(nid,eid):continue
                    hits=[*segment_hits(line,wire),*[q for q in wire if project(q,line)[0]<=2]]
                    if any(wn!=nid or math.dist(q,target)>4 for q in hits):protected=True;break
                if protected:
                    report['rejected'].append(dict(component=cid,edge=eid,reason='protected_contact_or_branch'));continue
                candidates.append(dict(component=cid,pin=ref,net=nid,edge=eid,before=line,evidence=proof))
            if len(candidates)==1:plans.extend(candidates)
    if len(plans)>max_changes:return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    counts=Counter((p['net'],p['edge']) for p in plans)
    for p in plans:
        if counts[(p['net'],p['edge'])]!=1:continue
        del result['nets'][p['net']]['edges'][p['edge']]
        report['changes'].append(p)
    return result,report
