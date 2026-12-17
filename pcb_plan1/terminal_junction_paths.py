"""Read-only observed box-terminal routes to already-owned filled junctions."""
import math
import copy
import cv2
from collections import deque
import numpy as np
from .green_wire_layer import green_wire_mask
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .pixel_wire_trace import skeletonize,trace_contact
from .pixel_branch_networks import _prefix
from .edarace_bridge import parse_hypergraph
from .topology import project
from .segment import ink_mask


def _filled_disks(red):
    labels,disks=raw_junction_disks(red)
    disks={i:d for i,d in disks.items() if labels[round(d['centre'][1]),round(d['centre'][0])]==i}
    return labels,disks


def _junction_wire_ink(rgb,green,labels,disks):
    raw=green.astype(bool)|np.isin(labels,list(disks))
    # Colour overlap at an actual disk rim can be dark rather than red/green.
    # Retain those observed pixels only inside measured disk bounds.
    dark=(rgb.max(axis=2)<100)&ink_mask(rgb).astype(bool)
    for disk in disks.values():
        a,b,c,d=disk['bbox'];raw[b:d,a:c]|=dark[b:d,a:c]
    return raw


def _disk_tail(raw,start,disk):
    """Reach the centre through actual pixels inside the measured disk window."""
    a,b,c,d=disk['bbox'];start=tuple(start);target=tuple(map(round,disk['centre']))
    if not a-2<=start[0]<c+2 or not b-2<=start[1]<d+2:return None
    direct=np.rint(np.linspace(start,target,max(abs(start[i]-target[i]) for i in (0,1))+1)).astype(int)
    if all(0<=x<raw.shape[1] and 0<=y<raw.shape[0] and raw[y,x] for x,y in direct):
        return direct.tolist()
    pending=deque([start]);previous={start:None}
    while pending:
        p=pending.popleft()
        if p==target:
            path=[]
            while p is not None:path.append(list(p));p=previous[p]
            return path[::-1]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                q=(p[0]+dx,p[1]+dy)
                if q not in previous and a-2<=q[0]<c+2 and b-2<=q[1]<d+2 and 0<=q[0]<raw.shape[1] and 0<=q[1]<raw.shape[0] and raw[q[1],q[0]]:
                    previous[q]=p;pending.append(q)
    return None


def propose_terminal_junction_paths(geometry,rgb,origin,*,max_steps=64):
    if type(max_steps) is not int or not 8<=max_steps<=256:raise ValueError('Bounded path budget required')
    if not any(c['type']=='box' and geometry['pins'].get(cid) for cid,c in geometry['components'].items()):
        return dict(proposals=[],rejected=[],network_mutation_authorized=False,reason='no_box_terminals')
    green,_=green_wire_mask(rgb);labels,disks=_filled_disks(_red_mask(rgb))
    raw=_junction_wire_ink(rgb,green,labels,disks)
    try:skeleton=skeletonize(raw)
    except ValueError as error:
        if str(error)!='Skeleton iteration budget exhausted':raise
        return dict(proposals=[],rejected=[dict(reason='skeleton_iteration_budget')],network_mutation_authorized=False)
    owners={};net_edges={}
    for nid,net in geometry['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],geometry['components']):owners.setdefault(ref,[]).append(nid)
        net_edges[nid]=[[[p['x'],origin-p['y']] for p in edge] for edge in net['edges'].values()]
    proposals=[];rejected=[]
    for cid,component in geometry['components'].items():
        if component['type']!='box':continue
        a,b,c,d=component['bbox'];box=[a,origin-d,c,origin-b]
        for key,pin in geometry['pins'].get(cid,{}).items():
            ref=cid+'.'+key.removeprefix('pin_');nets=owners.get(ref,[])
            if len(nets)!=1:continue
            point=[pin['point']['x'],origin-pin['point']['y']];x,y=point
            side='left' if x<box[0] else 'right' if x>box[2] else 'top' if y<box[1] else 'bottom' if y>box[3] else None
            if side is None:continue
            trace=trace_contact(skeleton,raw,point,side,max_steps=max_steps)
            if not trace['path']:continue
            prefix=_prefix(raw,point,trace['path'][0],side,4)
            if prefix is None:continue
            targets=[(v,_disk_tail(raw,trace['path'][-1],v)) for v in disks.values()]
            targets=[(v,tail) for v,tail in targets if tail is not None]
            if len(targets)!=1:continue
            target=targets[0][0]['centre'];edges=net_edges[nets[0]]
            if not any(math.dist(target,p)<=3 for edge in edges for p in edge):continue
            path=prefix+trace['path'][1:]+targets[0][1][1:]
            if all(any(project(p,[edge[i],edge[i+1]])[0]<=2 for edge in edges for i in range(len(edge)-1)) for p in path):continue
            proposals.append(dict(pin=ref,net=nets[0],point=point,side=side,target=target,path=path,
                                  junction_bbox=targets[0][0]['bbox'],
                                  trace_reason=trace['reason'],crossings=trace['crossings']))
    return dict(proposals=proposals,rejected=rejected,network_mutation_authorized=False,
                scope='Raw pixel routes only; no edge serialization or net merging')


def restore_terminal_junction_edges(geometry,rgb,origin):
    """Add proven paths inside their existing net; never change membership."""
    proposal=propose_terminal_junction_paths(geometry,rgb,origin)
    result=copy.deepcopy(geometry);added=[];rejected=list(proposal['rejected'])
    if not proposal['proposals']:
        return result,dict(added=[],rejected=rejected,net_membership_changed=False)
    green,_=green_wire_mask(rgb);labels,disks=_filled_disks(_red_mask(rgb))
    raw=_junction_wire_ink(rgb,green,labels,disks)
    for row in proposal['proposals']:
        net=result['nets'][row['net']]
        old_edges=[[[p['x'],origin-p['y']] for p in edge] for edge in net['edges'].values()]
        anchors={tuple(p) for edge in old_edges for p in edge if math.dist(p,row['target'])<=3}
        if not anchors:continue
        anchor=min(anchors,key=lambda p:(math.dist(p,row['target']),p))
        if any(math.dist(p,anchor)>2 for p in anchors):
            rejected.append(dict(pin=row['pin'],reason='ambiguous_existing_anchor'));continue
        tail=_disk_tail(raw,row['path'][-1],dict(bbox=row['junction_bbox'],centre=anchor))
        if tail is None:continue
        path=row['path']+tail[1:]
        route_mask=np.zeros(raw.shape,np.uint8)
        for x,y in path:route_mask[y,x]=1
        distance=cv2.distanceTransform(1-route_mask,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        vertices=cv2.approxPolyDP(np.array(path,np.float32),.7,False)[:,0,:].astype(float).tolist()
        vertices[0]=list(row['point']);vertices[-1]=list(anchor)
        compact=[]
        for vertex in vertices:
            while len(compact)>=2 and project(compact[-1],[compact[-2],vertex])[0]<1e-9:
                compact.pop()
            compact.append(vertex)
        vertices=compact
        valid=True
        for a,b in zip(vertices,vertices[1:]):
            points=np.rint(np.linspace(a,b,max(2,math.ceil(math.dist(a,b))*4+1))).astype(int)
            if (points[:,0]<0).any() or (points[:,0]>=raw.shape[1]).any() or (points[:,1]<0).any() or (points[:,1]>=raw.shape[0]).any():valid=False;break
            if max(distance[points[:,1],points[:,0]])>1.000001:valid=False;break
        if not valid:
            rejected.append(dict(pin=row['pin'],reason='unsupported_simplified_path'));continue
        if all(any(project(p,[edge[i],edge[i+1]])[0]<=2 for edge in old_edges for i in range(len(edge)-1)) for p in path):continue
        for a,b in zip(vertices,vertices[1:]):
            if math.dist(a,b)<1:continue
            number=1
            while 'edge_'+str(number) in net['edges']:number+=1
            key='edge_'+str(number);net['edges'][key]=[dict(x=float(p[0]),y=float(origin-p[1])) for p in (a,b)]
        added.append(dict(pin=row['pin'],net=row['net'],vertices=vertices))
    return result,dict(added=added,rejected=rejected,net_membership_changed=False)
