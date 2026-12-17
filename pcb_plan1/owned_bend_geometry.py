"""Preserve observed wire corners when an owned pin snapped the endpoint.

Only existing edge geometry is decomposed. Original extracted wires, complete
pin contact evidence and unique existing network ownership are all required.
"""
import copy
import math
from collections import Counter,defaultdict

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph,split_ref
from .pin_transition_evidence import observe_owned_pin_bend
from .power import _red_mask
from .short_wire_review import raw_colour_connected,colour_support
from .topology import project,segment_hits


def restore_owned_wire_bends(output,rgb,raw_wires,origin,*,junctions=None,max_changes=16):
    if type(max_changes) is not int or not 0<=max_changes<=32:
        raise ValueError('Bounded owned bend geometry budget required')
    result=copy.deepcopy(output);report=dict(changes=[],rejected=[])
    if junctions is None or origin!=rgb.shape[0] or max_changes==0 or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return result,report
    if len(raw_wires)>4096:return result,dict(changes=[],rejected=[dict(reason='wire_inventory_budget')])
    key=lambda p:tuple(round(float(v),6) for v in p)
    points={cid+'.'+k.removeprefix('pin_'):[v['point']['x'],origin-v['point']['y']]
            for cid,g in output['pins'].items() for k,v in g.items()}
    owners=defaultdict(list)
    for nid,n in output['nets'].items():
        for ref in parse_hypergraph(n['hyperGraph'],output['components']):owners[ref].append(nid)
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in edge])
           for nid,n in output['nets'].items() for eid,edge in n['edges'].items()]
    if len(points)>8192 or len(edges)>8192:return result,dict(changes=[],rejected=[dict(reason='geometry_inventory_budget')])
    pin_index=defaultdict(list);wire_index=defaultdict(list)
    for ref,p in points.items():pin_index[key(p)].append(ref)
    for i,line in enumerate(raw_wires):
        try:arr=np.asarray(line,dtype=float)
        except (TypeError,ValueError):continue
        if arr.shape!=(2,2) or not np.isfinite(arr).all() or math.dist(*arr)<8 or min(abs(arr[0]-arr[1]))>1:continue
        for a,b in (arr,arr[::-1]):wire_index[key(a)].append((i,b.tolist(),a.tolist()))
    boxes={cid:[v['bbox'][0],origin-v['bbox'][3],v['bbox'][2],origin-v['bbox'][1]]
           for cid,v in output['components'].items()}
    pixels=rgb.astype(np.int16)
    red=_red_mask(rgb)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    ink=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
    blank=np.zeros_like(green);plans=[];attempts=0
    for nid,eid,line in edges:
        for end in (0,1):
            p,far=line[end],line[1-end];refs=pin_index.get(key(p),[])
            if len(refs)!=1 or owners[refs[0]]!=[nid]:continue
            ref=refs[0];resolved=split_ref(ref,output['components'])
            if resolved is None:continue
            cid=resolved[0]
            if cid not in boxes or output['components'][cid].get('type')!='box':continue
            face=body_end(p,boxes[cid])
            if face is None:continue
            for index,corner,raw_far in wire_index.get(key(far),[]):
                if attempts>=128:return result,dict(changes=[],rejected=[dict(reason='proof_budget')])
                attempts+=1
                if math.dist(far,raw_far)>1e-5 or not .5<=math.dist(p,corner)<=3:continue
                delta=np.asarray(far)-corner;axis=int(np.argmax(abs(delta)));cross=1-axis
                if abs(p[axis]-corner[axis])>1 or abs(p[cross]-corner[cross])<.5:continue
                direction=np.zeros(2);direction[axis]=1 if delta[axis]>0 else -1
                if abs(float(np.dot(direction,np.asarray(p)-face)))>.01:continue
                px,py=map(round,p);cx,cy=map(round,corner)
                if not (0<=px<rgb.shape[1] and 0<=py<rgb.shape[0]
                        and 0<=cx<rgb.shape[1] and 0<=cy<rgb.shape[0]):continue
                # A distinct contact must leave a mixed terminal and reach a
                # measured green corner. Movement within a green stroke, or
                # within the antialias blend itself, is not another wire.
                if not ink[py,px] or red[py,px] or green[py,px] or not green[cy,cx]:continue
                proof=observe_owned_pin_bend(output,rgb,origin,ref,(np.asarray(p)+8*direction).tolist())
                if not proof['accepted'] or proof.get('net')!=nid:continue
                stub=[p,corner];main=[corner,far]
                samples=np.rint(np.linspace(*stub,max(3,math.ceil(math.dist(*stub))*2+1))).astype(int)
                x,y=samples.T
                if ((x<0).any() or (y<0).any() or (x>=rgb.shape[1]).any() or (y>=rgb.shape[0]).any()
                        or not ink[y,x].all() or red[y,x].any()):continue
                if not raw_colour_connected(ink,blank,stub) or not raw_colour_connected(ink,blank,main):continue
                support=colour_support(blank,green,main)['green_support']
                if support is None or support<.8:continue
                path=np.rint(np.linspace(*main,math.ceil(math.dist(*main))+1)).astype(int)
                xs,ys=path.T
                if (xs<0).any() or (ys<0).any() or (xs>=rgb.shape[1]).any() or (ys>=rgb.shape[0]).any():continue
                if any(((xs>=a)&(xs<=c)&(ys>=b)&(ys<=d)).any() for a,b,c,d in boxes.values()):continue
                if any(other!=ref and project(q,stub)[0]<=2 for other,q in points.items()):continue
                if any(other!=ref and project(q,main)[0]<=2 and
                       not (math.dist(q,far)<=3 and owners[other]==[nid]) for other,q in points.items()):continue
                protected=False
                for j in junctions:
                    q=j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']]
                    if ((project(q,stub)[0]<=2 or project(q,main)[0]<=2)
                            and not (j.get('connected') is True and math.dist(q,far)<=3)):
                        protected=True;break
                for wn,we,wire in edges:
                    if (wn,we)==(nid,eid):continue
                    projections=[project(q,wire) for q in stub]
                    if all(d<=.5 and 0<=t<=1 for d,t,_ in projections):protected=True;break
                    hits=[*segment_hits(stub,wire),*segment_hits(main,wire),
                          *[q for q in wire if min(project(q,stub)[0],project(q,main)[0])<=2]]
                    if any(wn!=nid or min(math.dist(q,p),math.dist(q,far))>3 for q in hits):protected=True;break
                if protected:continue
                replacement=copy.deepcopy(line);replacement[end]=corner
                plans.append(dict(component=cid,pin=ref,net=nid,edge=eid,before=line,
                                  after=replacement,connector=stub,raw_wire_index=index,
                                  evidence=proof))
    if len(plans)>max_changes:return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    claims=Counter((p['net'],p['edge']) for p in plans)
    connector_claims=Counter(tuple(sorted(key(q) for q in p['connector'])) for p in plans)
    convert=lambda p:dict(x=float(p[0]),y=float(origin-p[1]))
    for plan in plans:
        if (claims[plan['net'],plan['edge']]!=1
                or connector_claims[tuple(sorted(key(q) for q in plan['connector']))]!=1):continue
        net=result['nets'][plan['net']];net['edges'][plan['edge']]=list(map(convert,plan['after']))
        index=1
        while 'edge_'+str(index) in net['edges']:index+=1
        net['edges']['edge_'+str(index)]=list(map(convert,plan['connector']))
        report['changes'].append(plan)
    return result,report
