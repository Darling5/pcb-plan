"""Restore an axis endpoint to an existing same-net filled-disk anchor.

Image continuity is required for the entire extension. No new edges, network
membership, component geometry or pins are created. Not enabled by default.
"""
import copy
import math
import numpy as np
from .terminal_junction_paths import _filled_disks
from .power import _red_mask
from .green_wire_layer import green_wire_mask
from .segment import ink_mask


def observed_axis_routes(rgb):
    green,_=green_wire_mask(rgb)
    _,disks=_filled_disks(_red_mask(rgb))
    ink=ink_mask(rgb).astype(bool)
    rows=[]
    for disk in disks.values():
        cx,cy=map(round,disk['centre']);a,b,c,d=disk['bbox']
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            reach=max(c-a,d-b)//2+4
            route=[(cx+dx*i,cy+dy*i) for i in range(reach+1)]
            if any(x<0 or y<0 or x>=rgb.shape[1] or y>=rgb.shape[0] for x,y in route):continue
            hits=[i for i,(x,y) in enumerate(route) if green[y,x] and not(a<=x<c and b<=y<d)]
            if not hits:continue
            route=route[:hits[0]+1]
            if all(ink[y,x] for x,y in route):
                rows.append(dict(centre=[cx,cy],target=list(route[-1]),bbox=disk['bbox']))
    return rows


def restore_disk_rim_endpoints(geometry,rgb,origin):
    result=copy.deepcopy(geometry);routes=observed_axis_routes(rgb)
    ink=ink_mask(rgb).astype(bool);changes=[]
    for nid,net in result['nets'].items():
        anchors=[[p['x'],origin-p['y']] for edge in net['edges'].values() for p in edge]
        for eid,edge in net['edges'].items():
            if len(edge)!=2:continue
            for i in (0,1):
                point=[edge[i]['x'],origin-edge[i]['y']]
                other=[edge[1-i]['x'],origin-edge[1-i]['y']];candidates=set()
                for row in routes:
                    if math.dist(point,row['target'])>1:continue
                    same={tuple(a) for a in anchors if math.dist(a,row['centre'])<=1}
                    if len(same)!=1:continue
                    anchor=next(iter(same));v=np.array(other)-point;w=np.array(point)-anchor
                    if np.linalg.norm(v)<2 or np.linalg.norm(w)<2:continue
                    if abs(v[0]*w[1]-v[1]*w[0])>np.linalg.norm(v):continue
                    if float(np.dot(v,w))<=0:continue
                    samples=np.rint(np.linspace(anchor,point,max(2,math.ceil(math.dist(anchor,point))*4+1))).astype(int)
                    if any(x<0 or y<0 or x>=ink.shape[1] or y>=ink.shape[0] or not ink[y,x] for x,y in samples):continue
                    candidates.add(anchor)
                if len(candidates)!=1:continue
                target=list(next(iter(candidates)))
                edge[i]=dict(x=float(target[0]),y=float(origin-target[1]))
                changes.append(dict(net=nid,edge=eid,index=i,before=point,after=target))
    return result,dict(changes=changes,net_membership_changed=False)
