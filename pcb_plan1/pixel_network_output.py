"""Render complete pixel-route proposals without borrowing legacy wire geometry."""
from collections import deque
import copy
import math

import cv2
import numpy as np


VECTORS={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}


def _supported_line(distance,a,b):
    for x,y in np.linspace(a,b,max(2,math.ceil(math.dist(a,b)*2)+1)):
        xx,yy=round(float(x)),round(float(y))
        if not 0<=xx<distance.shape[1] or not 0<=yy<distance.shape[0] or distance[yy,xx]>1.01:
            raise ValueError('Simplified wire lacks raw stroke support')


def _raw_tail(raw, start, end):
    start,end=tuple(start),tuple(end)
    if start==end:return [start]
    x,y=end
    if not (0<=x<raw.shape[1] and 0<=y<raw.shape[0] and raw[y,x]):
        raise ValueError('Junction anchor is not observed ink')
    if max(abs(start[0]-x),abs(start[1]-y))>4:
        raise ValueError('Unbounded junction tail')
    queue=deque([start]);previous={start:None}
    while queue:
        p=queue.popleft()
        if p==end:break
        for dx,dy in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            q=(p[0]+dx,p[1]+dy)
            if (q in previous or not 0<=q[0]<raw.shape[1] or not 0<=q[1]<raw.shape[0]
                    or max(abs(q[0]-x),abs(q[1]-y))>4 or not raw[q[1],q[0]]):continue
            previous[q]=p;queue.append(q)
    if end not in previous:raise ValueError('Unproven junction tail')
    path=[];p=end
    while p is not None:path.append(p);p=previous[p]
    return path[::-1]


def render_pixel_networks(raw, terminals, proposal):
    """Image-coordinate physical nets plus evidence; not a scored accuracy claim."""
    raw=np.asarray(raw,dtype=bool)
    if raw.ndim!=2 or not proposal.get('complete'):
        raise ValueError('Complete raw-pixel traversal required')
    by_ref={t['ref']:t for t in terminals}
    groups=proposal['physical_groups'];flat=[r for g in groups for r in g]
    if len(flat)!=len(set(flat)) or set(flat)!=set(by_ref) or len(by_ref)!=len(terminals):
        raise ValueError('Physical group/terminal inventory mismatch')
    group_index={ref:i for i,g in enumerate(groups) for ref in g}
    branches=[tuple(j['point']) for j in proposal['branches']]
    distance=cv2.distanceTransform((~raw).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    edges=[{} for _ in groups];supported_paths=0;corridors={};duplicate_paths=0
    for trace in proposal['traces']:
        if not trace['path']:continue
        prefix=trace.get('supported_prefix')
        if not prefix:raise ValueError('Trace lacks contact support evidence')
        members=trace.get('physical_members') or []
        if not members or any(group_index.get(r)!=group_index.get(members[0]) for r in members):
            raise ValueError('Trace physical ownership is inconsistent')
        index=group_index[members[0]]
        path=[tuple(p) for p in prefix[:-1]]+[tuple(p) for p in trace['path']]
        junction=trace.get('approved_junction')
        if junction:path+=_raw_tail(raw,path[-1],junction['point'])[1:]
        if trace['reason']=='loop':
            if max(abs(path[-1][0]-path[0][0]),abs(path[-1][1]-path[0][1]))>1:
                raise ValueError('Unproven cycle closure')
            path.append(path[0])
        for x,y in path:
            if not 0<=x<raw.shape[1] or not 0<=y<raw.shape[0] or not raw[y,x]:
                raise ValueError('Trace uses an unobserved pixel')
        if any(max(abs(a[0]-b[0]),abs(a[1]-b[1]))>1 for a,b in zip(path,path[1:])):
            raise ValueError('Trace jumps a raw-pixel gap')
        # Stop an arriving branch at a proven terminal instead of drawing its
        # internal symbol lead as an external wire. Membership is never inferred
        # by distance here: the terminal must already belong to this route.
        arrival=None
        for i in range(1,len(path)):
            vx,vy=path[i][0]-path[i-1][0],path[i][1]-path[i-1][1]
            for ref in members:
                t=by_ref[ref];dx,dy=VECTORS[t['side']]
                if vx*dx+vy*dy<0 and math.dist(path[i],t['point'])<=1.1:
                    arrival=(i,t);break
            if arrival:break
        if arrival:path=path[:arrival[0]+1]
        geometry=[]
        for p in path:
            nearby=[b for b in branches if max(abs(p[0]-b[0]),abs(p[1]-b[1]))<=3]
            if len(nearby)>1:raise ValueError('Overlapping branch normalization regions')
            q=nearby[0] if nearby else p
            if not geometry or q!=geometry[-1]:geometry.append(q)
        if trace['origin'][0]=='terminal':geometry[0]=tuple(by_ref[trace['origin'][1]]['point'])
        elif trace['origin'][0]=='junction':geometry[0]=tuple(trace['origin'][2:])
        if arrival:geometry[-1]=tuple(arrival[1]['point'])
        elif junction:geometry[-1]=tuple(junction['point'])
        if len(geometry)<2:continue
        start_key=tuple(trace['origin'])
        end_key=(('terminal',arrival[1]['ref']) if arrival else
                 ('junction',junction['kind'],*junction['point']) if junction else
                 ('endpoint',*geometry[-1]))
        pair=(index,tuple(sorted((start_key,end_key))))
        if trace['reason']=='loop' and (not arrival or
                (trace['origin'][0]=='terminal' and arrival[1]['ref']==trace['origin'][1])):
            pair=(index,('closed_cycle',))
        pixels=frozenset((round(p[0]),round(p[1])) for p in geometry)
        near=lambda points:{(x+dx,y+dy) for x,y in points for dx in (-1,0,1) for dy in (-1,0,1)}
        # Reverse traversals must not emit the same stroke twice. Require both
        # topological endpoints AND the same one-pixel raster corridor. Distinct
        # parallel paths separated by a white pixel remain distinct routes.
        if any(pixels<=near(old) and old<=near(pixels) for old in corridors.get(pair,[])):
            duplicate_paths+=1;continue
        corridors.setdefault(pair,[]).append(pixels)
        # One raster-cell diagonal is the quantization bound, not a metric-
        # selected endpoint tolerance. Every fitted line still needs raw ink.
        closed=math.dist(geometry[0],geometry[-1])<1e-8
        vertices=cv2.approxPolyDP(np.array(geometry,np.float32).reshape(-1,1,2),math.sqrt(2),closed)[:,0,:]
        if closed and len(vertices)>1:vertices=np.concatenate((vertices,vertices[:1]),axis=0)
        for first,second in zip(vertices,vertices[1:]):
            a,b=tuple(map(float,first)),tuple(map(float,second))
            if math.dist(a,b)<1e-8:continue
            _supported_line(distance,a,b)
            key=tuple(sorted((a,b)));edges[index][key]=[dict(x=a[0],y=a[1]),dict(x=b[0],y=b[1])]
        supported_paths+=1
    # All explicit terminal incidences remain segment boundaries, including
    # terminals reached by two traversals of a closed loop.
    for index,group in enumerate(groups):
        split={}
        for segment in edges[index].values():
            a,b=np.array([segment[0]['x'],segment[0]['y']]),np.array([segment[1]['x'],segment[1]['y']])
            vector=b-a;length2=float(vector@vector);cuts={0.:tuple(a),1.:tuple(b)}
            for ref in group:
                terminal=by_ref[ref];point=np.array(terminal['point'],float)
                parameter=float((point-a)@vector/length2)
                if not 0<parameter<1:continue
                outward=np.array(VECTORS[terminal['side']])
                if abs(float(vector@outward))/math.sqrt(length2)<.95:continue
                if np.linalg.norm(point-(a+parameter*vector))<=.75:cuts[parameter]=tuple(point)
            ordered=[p for _,p in sorted(cuts.items())]
            for start,end in zip(ordered,ordered[1:]):
                if math.dist(start,end)<1e-8:continue
                _supported_line(distance,start,end)
                key=tuple(sorted((start,end)))
                split[key]=[dict(x=float(start[0]),y=float(start[1])),dict(x=float(end[0]),y=float(end[1]))]
        edges[index]=split
    nets={f'NET_{i+1:04d}':dict(hyperGraph='('+','.join(group)+')',
            edges={f'edge_{j+1}':segment for j,(_,segment) in enumerate(sorted(edges[i].items()))})
          for i,group in enumerate(groups)}
    return dict(nets=nets,supported_paths=supported_paths,
                emitted_edges=sum(len(e) for e in edges),duplicate_paths=duplicate_paths,
                network_mutation_authorized=False)


def materialize_pixel_output(geometry, terminals, rendered, height):
    """Replace complete physical nets only when the geometry inventory is exact."""
    expected={cid+'.'+key.removeprefix('pin_'):(p['point']['x'],height-p['point']['y'])
              for cid,bank in geometry['pins'].items() for key,p in bank.items()}
    supplied={t['ref']:tuple(t['point']) for t in terminals}
    if expected!=supplied:raise ValueError('Final geometry and pixel terminal inventory differ')
    members=[r for net in rendered['nets'].values() for r in net['hyperGraph'].strip('()').split(',') if r]
    if len(members)!=len(set(members)) or set(members)!=set(expected):
        raise ValueError('Pixel output does not cover the complete pin inventory')
    result=copy.deepcopy(geometry);result['nets']=copy.deepcopy(rendered['nets'])
    for net in result['nets'].values():
        for segment in net['edges'].values():
            for point in segment:point['y']=height-point['y']
    return result


def apply_pixel_network_output(geometry, detections, rgb, conductor_mask, origin):
    """Atomic opt-in replacement for a completely verified typed inventory."""
    from .observed_passive_contacts import compose_observed_terminal_ink,observed_terminal_side
    from .pixel_branch_networks import propose_pixel_networks

    report=dict(accepted=False,reason=None,logical_aliases_validated=False,
                accuracy_validated=False,network_mutation_authorized=False)
    trusted=[d for d in detections if d.get('interior_dualrow_image_evidence') is True
             or d.get('observed_passive_contacts') is not None or d.get('filled_port_image_evidence') is True]
    if {d['designator'] for d in trusted}!=set(geometry['components']):
        return copy.deepcopy(geometry),dict(report,reason='unverified_component_inventory')
    terminals=[]
    for device in trusted:
        a,b,c,d=device['bbox']
        if not device.get('pins'):
            return copy.deepcopy(geometry),dict(report,reason='unverified_terminal_inventory')
        for pin in device['pins']:
            side=observed_terminal_side(device,pin)
            if side is None:
                return copy.deepcopy(geometry),dict(report,reason='unverified_terminal_side')
            terminals.append(dict(ref=device['designator']+'.'+str(pin['number']),
                                  point=list(pin['point']),side=side))
    try:
        mask,ownership=compose_observed_terminal_ink(rgb,conductor_mask,trusted)
        proposal=propose_pixel_networks(mask,terminals,allow_t_junctions=True,allow_filled_junctions=True)
        if not proposal['complete']:
            return copy.deepcopy(geometry),dict(report,reason='unresolved_pixel_traversal',
                                                unresolved=proposal['unresolved'])
        rendered=render_pixel_networks(mask,terminals,proposal)
        result=materialize_pixel_output(geometry,terminals,rendered,origin)
    except ValueError as error:
        return copy.deepcopy(geometry),dict(report,reason='pixel_evidence_rejected',detail=str(error))
    return result,dict(report,accepted=True,network_mutation_authorized=True,
        terminal_count=len(terminals),physical_groups=len(proposal['physical_groups']),
        branches=len(proposal['branches']),directional_traces=len(proposal['traces']),
        emitted_edges=rendered['emitted_edges'],duplicate_paths=rendered['duplicate_paths'],
        ownership=ownership,complete_physical_traversal=True)
