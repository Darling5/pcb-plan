"""Read-only local edge ownership evidence for newly observed connector pins."""
import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask
from .topology import project


def axial_crossings(rgb, pins, side, max_distance=256):
    """Report straight-stroke crossings, without deciding junction connectivity."""
    if side not in ('left','right','top','bottom') or len(pins)>128 or not 1<=max_distance<=512:
        raise ValueError('Bounded axial observation required')
    green,_=green_wire_mask(rgb)
    dx,dy={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}[side]
    nx,ny=-dy,dx
    def stroke(x,y):
        return any(0<=y+k*ny<green.shape[0] and 0<=x+k*nx<green.shape[1]
                   and green[y+k*ny,x+k*nx] for k in (-1,0,1))
    def transverse(x,y,k):
        return any(0<=y+k*ny+j*dy<green.shape[0] and 0<=x+k*nx+j*dx<green.shape[1]
                   and green[y+k*ny+j*dy,x+k*nx+j*dx] for j in (-1,0,1))
    result=[]
    for pin in pins:
        x,y=map(round,pin['point']);groups=[];gap=0
        for distance in range(1,max_distance+1):
            px,py=x+distance*dx,y+distance*dy
            gap=0 if stroke(px,py) else gap+1
            if gap>=3:break
            if (stroke(px,py) and all(stroke(px+k*dx,py+k*dy) for k in (6,8))
                    and all(transverse(px,py,k) for k in (-4,-3,3,4))):
                if not groups or distance-groups[-1][-1]>3:groups.append([])
                groups[-1].append(distance)
        points=[[x+float(np.mean(g))*dx,y+float(np.mean(g))*dy] for g in groups]
        result.append(dict(number=pin['number'],crossing_points=points,
                           connection_verdict=None))
    return dict(contacts=result,network_mutation_authorized=False)


def inspect_contacts(output, rgb, pins, side, y_origin):
    if len(pins)>128 or side not in ('left','right','top','bottom'):
        raise ValueError('Bounded contacts and a measured outward side required')
    green,_=green_wire_mask(rgb)
    _,labels,_,_=cv2.connectedComponentsWithStats(green.astype(np.uint8),connectivity=8)
    def regions(point):
        x,y=map(round,point)
        if not (1<=x<labels.shape[1]-1 and 1<=y<labels.shape[0]-1):
            return set()
        return set(map(int,np.unique(labels[y-1:y+2,x-1:x+2])))-{0}
    owners={}
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            owners.setdefault(ref,set()).add(nid)
    witnesses={}
    for cid,group in output['pins'].items():
        for key,pin in group.items():
            region=regions([pin['point']['x'],y_origin-pin['point']['y']])
            if len(region)==1:
                witnesses.setdefault(next(iter(region)),set()).update(owners.get(cid+'.'+key.removeprefix('pin_'),set()))
    delta={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}[side]
    rows=[]
    for pin in pins:
        probe=[pin['point'][i]+2*delta[i] for i in (0,1)]
        region=regions(probe)
        local={nid for nid,net in output['nets'].items() for edge in net['edges'].values()
               if project(probe,[[p['x'],y_origin-p['y']] for p in edge])[0]<=1}
        terminal_owners=witnesses.get(next(iter(region)),set()) if len(region)==1 else set()
        consistent=len(local)==1 and local<=terminal_owners
        rows.append(dict(number=pin['number'],point=pin['point'],probe=probe,
                         raw_regions=sorted(region),local_edge_owners=sorted(local),
                         region_terminal_owners=sorted(terminal_owners),
                         local_owner_witnessed=consistent))
    return dict(contacts=rows,network_mutation_authorized=False,
                limitation='Raw region membership does not resolve crossings or terminal path ownership.')
