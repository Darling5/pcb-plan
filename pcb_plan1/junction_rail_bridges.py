"""Decompose three existing wire arms at a source-proven staggered junction.

Opposed green rails must have disjoint measured cross-sections. This never
adds terminal/node padding, joins nets, changes identities or fills a white gap.
"""
import copy
import math
from collections import Counter,defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .passive_terminal_bend_wires import _one_raw_polyline
from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .topology import project,segment_hits


def green_arm_bands(green,node):
    cx,cy=node['point'];radius=math.ceil(node['core_radius']);arms=[]
    for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
        bands=[];valid=True
        for step in range(radius+2,radius+8):
            fixed=round(cx+dx*step if dx else cy+dy*step)
            cross=round(cy if dx else cx);lo,hi=cross-radius-1,cross+radius+2
            if lo<0 or hi>green.shape[0 if dx else 1] or not 0<=fixed<green.shape[1 if dx else 0]:
                valid=False;break
            profile=green[lo:hi,fixed] if dx else green[fixed,lo:hi]
            xs=np.flatnonzero(profile)+lo
            runs=np.split(xs,np.flatnonzero(np.diff(xs)>1)+1)
            runs=[r for r in runs if 1<=len(r)<=5]
            if len(runs)!=1:
                valid=False;break
            bands.append([int(runs[0][0]),int(runs[0][-1])])
        if valid:
            lower=max(b[0] for b in bands);upper=min(b[1] for b in bands)
            if lower<=upper:
                arms.append(dict(direction=[dx,dy],band=[lower,upper],median=(lower+upper)/2))
    return arms


def observe_junction_rail_bridges(output,rgb,origin):
    reject=lambda why:dict(proposals=[],rejected=[dict(reason=why)],prediction_mutation_authorized=False)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or origin!=rgb.shape[0] or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return reject('image_context_budget')
    pins=[[p['point']['x'],origin-p['point']['y']] for g in output['pins'].values() for p in g.values()]
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in edge]) for nid,n in output['nets'].items() for eid,edge in n['edges'].items()]
    if len(pins)>8192 or len(edges)>8192:
        return reject('geometry_budget')
    groups=defaultdict(list)
    for nid,eid,line in edges:
        if len(line)!=2 or not all(math.isfinite(v) for p in line for v in p):
            return reject('invalid_edge')
        for end in (0,1):
            groups[tuple(line[end])].append((nid,eid,end,line))
    groups={p:g for p,g in groups.items() if len(g)==3 and len({row[0] for row in g})==1 and len({row[1] for row in g})==3}
    if len(groups)>512:
        return reject('junction_budget')
    p=rgb.astype(np.int16);red=_red_mask(rgb)
    green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25)
    radii=cv2.distanceTransform(red.astype(np.uint8),cv2.DIST_L2,5)
    ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    boxes=[[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for c in output['components'].values()]
    proposals=[]
    for vertex,incident in groups.items():
        nid=incident[0][0]
        if not parse_hypergraph(output['nets'][nid]['hyperGraph'],output['components']):
            continue
        node=attached_junction_centre(red,green,vertex,radii=radii)
        if node is None:
            continue
        radius=node['core_radius'];centre=node['point']
        if any(math.dist(q,centre)<=radius+2 for q in pins):
            continue
        if any(math.dist(centre,[min(max(centre[0],a),c),min(max(centre[1],b),d)])<=radius+1 for a,b,c,d in boxes):
            continue
        arms=green_arm_bands(green,node)
        if len(arms)!=3:
            continue
        indexed={tuple(a['direction']):a for a in arms}
        pair=next(((a,b) for a,b in (((-1,0),(1,0)),((0,-1),(0,1))) if a in indexed and b in indexed),None)
        if pair is None:
            continue
        first,last=[indexed[d] for d in pair]
        if min(first['band'][1],last['band'][1])>=max(first['band'][0],last['band'][0]):
            continue
        third=next(a for a in arms if tuple(a['direction']) not in pair)
        axis=1 if pair[0][0] else 0;cross=1-axis
        cross_value=vertex[cross] if third['band'][0]<=vertex[cross]<=third['band'][1] else third['median']
        anchors=[]
        for arm in (first,last):
            q=list(vertex);q[cross]=cross_value
            q[axis]=vertex[axis] if arm['band'][0]<=vertex[axis]<=arm['band'][1] else arm['median']
            anchors.append(q)
        length=math.dist(*anchors)
        if not 1<=length<=min(5,radius) or any(math.dist(q,vertex)>5 for q in anchors):
            continue
        samples=np.rint(np.linspace(*anchors,max(2,math.ceil(length)*4+1))).astype(int)
        if not red[samples[:,1],samples[:,0]].all():
            continue
        branch_anchor=max(anchors,key=lambda q:third['direction'][axis]*q[axis])
        targets={pair[0]:anchors[0],pair[1]:anchors[1],tuple(third['direction']):branch_anchor}
        mapped={};updates=[];valid=True
        for _,eid,end,line in incident:
            far=line[1-end];delta=np.asarray(far)-vertex
            k=int(np.argmax(abs(delta)));direction=tuple((1 if delta[i]>0 else -1) if i==k else 0 for i in (0,1))
            if (math.dist(vertex,far)<=radius+3 or direction not in targets or direction in mapped
                    or abs(delta[k])/math.dist(vertex,far)<.95):
                valid=False;break
            target=targets[direction]
            if not _one_raw_polyline(ink,[target,far]):
                valid=False;break
            mapped[direction]=eid
            after=copy.deepcopy(line);after[end]=list(target)
            updates.append(dict(edge=eid,end=end,before=line,after=after))
        if not valid or len(mapped)!=3:
            continue
        owned={row[1] for row in incident}
        for onid,eid,line in edges:
            if onid==nid and eid in owned:
                continue
            if (segment_hits(anchors,line) or any(project(q,anchors)[0]<=2 for q in line)
                    or project(centre,line)[0]<=radius):
                valid=False;break
        if valid:
            proposals.append(dict(net=nid,old_vertex=list(vertex),node=node,arms=arms,bridge=anchors,updates=updates))
    return dict(proposals=proposals,rejected=[],prediction_mutation_authorized=False)


def restore_junction_rail_bridges(output,rgb,origin,*,junctions=None,max_changes=8):
    if type(max_changes) is not int or not 0<=max_changes<=16:
        raise ValueError('Bounded junction-rail bridge budget required')
    result=copy.deepcopy(output);report=dict(changes=[],rejected=[])
    if junctions is None or max_changes==0:
        return result,report
    proposals=observe_junction_rail_bridges(output,rgb,origin)['proposals']
    claims=Counter((p['net'],u['edge']) for p in proposals for u in p['updates'])
    plans=[]
    for p in proposals:
        if any(claims[p['net'],u['edge']]!=1 for u in p['updates']):
            report['rejected'].append(dict(reason='shared_edge_claim'));continue
        if any(j.get('connected') is False and math.dist(j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']],p['node']['point'])<=p['node']['core_radius']+2 for j in junctions):
            report['rejected'].append(dict(reason='negative_junction_verdict'));continue
        plans.append(p)
    if len(plans)>max_changes:
        return result,dict(changes=[],rejected=[dict(reason='change_budget')])
    for p in plans:
        net=result['nets'][p['net']]
        for u in p['updates']:
            net['edges'][u['edge']]=[dict(x=float(x),y=float(origin-y)) for x,y in u['after']]
        key=next('edge_'+str(i) for i in range(1,len(net['edges'])+2) if 'edge_'+str(i) not in net['edges'])
        net['edges'][key]=[dict(x=float(x),y=float(origin-y)) for x,y in p['bridge']]
        report['changes'].append(dict(**p,edge=key))
    return result,report
