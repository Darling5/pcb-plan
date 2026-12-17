"""Read-only two-terminal paths through an entire observed green component.

The caller must independently establish complete symbol ownership for both
terminals. These geometric proposals do not authorize network mutation.
"""
import math
from collections import defaultdict
import cv2
import numpy as np
from .pixel_wire_trace import skeletonize


def propose_pair_paths(green,terminals,junctions,*,max_pixels=4096):
    green=np.asarray(green)
    if green.ndim!=2 or green.dtype!=np.bool_:raise ValueError('Raw boolean green mask required')
    if type(max_pixels) is not int or not 2<=max_pixels<=4096:raise ValueError('Bounded component required')
    report=dict(proposals=[],rejected=[],network_mutation_authorized=False,ownership_validation_required=True)
    if junctions is None:return report
    if len(terminals)>4096:raise ValueError('Terminal registry budget exceeded')
    h,w=green.shape;seen=set();owned=defaultdict(list)
    _,labels,stats,_=cv2.connectedComponentsWithStats(green.astype(np.uint8),8)
    def regions(point):
        x,y=map(round,point)
        if not 0<=x<w or not 0<=y<h:return set()
        return set(np.unique(labels[max(0,y-1):y+2,max(0,x-1):x+2]))-{0}
    for terminal in terminals:
        ref=terminal['ref'];point=terminal['point']
        if not isinstance(ref,str) or not ref or ref in seen:raise ValueError('Unique terminal identities required')
        if len(point)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in point):
            raise ValueError('Finite terminal positions required')
        seen.add(ref);ids=regions(point)
        for region in ids:owned[int(region)].append((terminal,len(ids)==1))
    for region,rows in owned.items():
        if len(rows)!=2 or not all(v for _,v in rows):continue
        x,y,bw,bh,area=map(int,stats[region])
        if area>max_pixels:continue
        if any(region in regions(j['point']) for j in junctions):
            report['rejected'].append(dict(region=region,reason='junction_on_path'));continue
        raw=labels[y:y+bh,x:x+bw]==region;sk=skeletonize(raw)
        pixels={(int(xx),int(yy)) for yy,xx in zip(*np.nonzero(sk))}
        def neighbors(p):
            a,b=p;out=[]
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    q=(a+dx,b+dy)
                    if not (dx or dy) or q not in pixels:continue
                    if dx and dy and ((a+dx,b) in pixels or (a,b+dy) in pixels):continue
                    out.append(q)
            return out
        adjacency={p:neighbors(p) for p in pixels}
        tips=[p for p,ns in adjacency.items() if len(ns)==1]
        if len(tips)!=2 or any(len(ns) not in (1,2) for ns in adjacency.values()):
            report['rejected'].append(dict(region=region,reason='branch_crossing_or_loop'));continue
        endpoints=[]
        for terminal,_ in rows:
            q=[terminal['point'][0]-x,terminal['point'][1]-y]
            matches=[p for p in tips if math.dist(q,p)<=1.5]
            if len(matches)!=1:break
            endpoints.append(matches[0])
        if len(endpoints)!=2 or endpoints[0]==endpoints[1]:continue
        def walk(start,end):
            path=[start];visited={start}
            while path[-1]!=end:
                options=[p for p in adjacency[path[-1]] if p not in visited]
                if len(options)!=1:return []
                path.append(options[0]);visited.add(options[0])
            return path if len(path)==len(pixels) else []
        forward=walk(*endpoints);reverse=walk(*reversed(endpoints))
        if not forward or forward!=list(reversed(reverse)):continue
        report['proposals'].append(dict(refs=[t['ref'] for t,_ in rows],region=region,
            path=[[a+x,b+y] for a,b in forward],bidirectional=True,entire_component_observed=True))
    return report
