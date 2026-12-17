"""Bounded physical-network proposals from directional raw-pixel traces.

Unmarked crossings share a pixel but not a route edge. Only verified branch
policies join their incoming routes; nearest-wire distance is never authority.
This module proposes evidence and never edits a serialized competition answer.
"""
from collections import deque
import math

import numpy as np

from .pixel_wire_trace import skeletonize, trace_contact


DIRECTIONS = {'left':(-1,0), 'right':(1,0), 'top':(0,-1), 'bottom':(0,1)}


def _prefix(raw, point, endpoint, side, limit):
    """A contiguous raw-ink corridor, including the terminal's own section."""
    x,y=map(round,point);ex,ey=endpoint;dx,dy=DIRECTIONS[side]
    distance=(ex-x)*dx+(ey-y)*dy
    if not 1 <= distance <= limit:
        return None
    paths={}
    for k in range(distance+1):
        candidates=[(x+k*dx-j*dy,y+k*dy+j*dx) for j in (-1,0,1)]
        candidates=[q for q in candidates if 0 <= q[1] < raw.shape[0]
                    and 0 <= q[0] < raw.shape[1] and raw[q[1],q[0]]]
        if k==0:
            paths={q:[q] for q in candidates}
        else:
            following={}
            for q in candidates:
                previous=sorted(p for p in paths if max(abs(q[0]-p[0]),abs(q[1]-p[1]))<=1)
                if previous:
                    following[q]=paths[previous[0]]+[q]
            paths=following
    return paths.get((ex,ey))


def _filled_four_arm(raw, point):
    """Conservative filled-node evidence outside measured normal stroke widths."""
    px,py=point;found=[];height,width=raw.shape
    for cy in range(py-3,py+4):
        for cx in range(px-3,px+4):
            if not 10<=cx<width-10 or not 10<=cy<height-10:
                continue
            if not raw[cy,cx]:continue
            thickness=[]
            for dx,dy in DIRECTIONS.values():
                spans=[]
                for step in range(6,10):
                    offsets=[j for j in range(-4,5) if raw[cy+step*dy+j*dx,cx+step*dx-j*dy]]
                    if not offsets or 0 not in offsets or max(offsets)-min(offsets)+1!=len(offsets):
                        break
                    spans.append(len(offsets))
                if len(spans)!=4 or max(spans)>5 or max(spans)-min(spans)>1:
                    break
                thickness.append(float(np.median(spans)))
            if len(thickness)!=4:
                continue
            horizontal=max(thickness[:2]);vertical=max(thickness[2:])
            ox,oy=math.ceil(vertical/2)+1,math.ceil(horizontal/2)+1
            if all(raw[cy+sy*oy,cx+sx*ox] for sx in (-1,1) for sy in (-1,1)):
                found.append((cx,cy))
    if not found:
        return None
    # Several normal-width offsets can observe the same dot. Do not invent a
    # centre between disconnected observations.
    center=tuple(map(lambda v:int(round(float(v))),np.median(found,axis=0)))
    if center not in found:
        return None
    return dict(kind='filled_node',point=list(center),arms=[list(v) for v in DIRECTIONS.values()])


def propose_pixel_networks(raw, terminals, *, allow_t_junctions=False,
                           allow_filled_junctions=False, max_traces=1024, max_steps=4096,
                           measured_filled_junctions=False):
    """Physical memberships only. ``complete`` covers traversal, not accuracy."""
    if (type(allow_t_junctions) is not bool or type(allow_filled_junctions) is not bool or
            type(measured_filled_junctions) is not bool or
            type(max_traces) is not int or not 1<=max_traces<=4096 or
            type(max_steps) is not int or not 1<=max_steps<=16384):
        raise ValueError('Explicit branch policies and bounded traversal required')
    raw=np.asarray(raw)
    if raw.ndim!=2 or not np.isin(raw,(0,1)).all() or not 1<=len(terminals)<=160:
        raise ValueError('A binary raw mask and bounded terminal inventory required')
    refs=[t['ref'] for t in terminals]
    if any(not isinstance(r,str) or not r for r in refs) or len(set(refs))!=len(refs):
        raise ValueError('Unique explicit terminal references required')
    for terminal in terminals:
        p=terminal['point']
        if (len(p)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in p)
                or not 0<=p[0]<raw.shape[1] or not 0<=p[1]<raw.shape[0]
                or terminal['side'] not in DIRECTIONS):
            raise ValueError('Finite terminal points and explicit outward directions required')
    skeleton=skeletonize(raw)
    measured_nodes=[]
    if measured_filled_junctions:
        from .measured_green_junctions import observe_green_junctions
        measured_nodes=[n for n in observe_green_junctions(raw.astype(bool))['nodes'] if n['connected'] is True]
    parent={};edges={};branches={};traces=[];unresolved=[]
    def root(node):
        parent.setdefault(node,node)
        current=node
        while parent[current]!=current:current=parent[current]
        while parent[node]!=node:
            following=parent[node];parent[node]=current;node=following
        return current
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[b]=a
    queue=deque()
    for terminal in terminals:
        origin=('terminal',terminal['ref']);root(origin)
        queue.append((origin,list(terminal['point']),terminal['side'],False))
    while queue and len(traces)<max_traces:
        origin,point,side,departing=queue.popleft();dx,dy=DIRECTIONS[side]
        start=[point[0]+4*dx,point[1]+4*dy] if departing else point
        result=trace_contact(skeleton,raw,start,side,max_steps=max_steps)
        path=result['path']
        record=dict(origin=list(origin),side=side,**result)
        traces.append(record)
        if not path:
            if departing or result['reason']!='no_outward_stroke':
                unresolved.append(dict(origin=list(origin),reason='missing_branch_stroke'))
            continue
        prefix=_prefix(raw,point,path[0],side,8 if departing else 4)
        if prefix is None:
            unresolved.append(dict(origin=list(origin),reason='unproven_seed_gap'))
            continue
        record['supported_prefix']=[list(p) for p in prefix]
        # The raw corridor proves attachment, but only directed skeleton edges
        # establish route overlap. A thick-stroke corridor must not join the
        # two channels of a nearby unmarked crossing through diagonal pixels.
        route=[tuple(p) for p in path]
        for a,b in zip(route,route[1:]):
            if a==b:continue
            key=tuple(sorted((a,b)))
            if key in edges:join(origin,edges[key])
            else:edges[key]=origin
        if result['reason']=='unresolved_junction':
            nodes=[n for n in measured_nodes if math.dist(n['point'],path[-1])<=2]
            if len(nodes)==1:
                # Short arms can terminate before the legacy ray-length
                # predicate. A separately measured filled core contracts the
                # arriving routes to one physical node. Only supplied terminal
                # traces are joined; no unseen terminal or branch is invented.
                node=nodes[0];key=('junction','measured_filled_node',*node['point'])
                join(origin,key);branches[key]=()
                record['approved_junction']=dict(kind='measured_filled_node',**node)
                continue
            junction=result.get('junction')
            allowed=bool(junction and junction['kind']=='t_endpoint' and allow_t_junctions)
            if not allowed and allow_filled_junctions:
                junction=_filled_four_arm(raw,path[-1]);allowed=junction is not None
            if not allowed:
                unresolved.append(dict(origin=list(origin),reason='unapproved_junction',point=path[-1]))
                continue
            key=('junction',junction['kind'],*junction['point'])
            arms=tuple(sorted(tuple(p) for p in junction['arms']))
            if key in branches and branches[key]!=arms:
                unresolved.append(dict(origin=list(origin),reason='inconsistent_junction'))
                continue
            join(origin,key)
            record['approved_junction']=junction
            if key not in branches:
                branches[key]=arms
                for arm in arms:
                    direction=next(name for name,vector in DIRECTIONS.items() if vector==arm)
                    queue.append((key,junction['point'],direction,True))
        elif result['reason'] not in ('endpoint','loop'):
            unresolved.append(dict(origin=list(origin),reason=result['reason']))
    if queue:unresolved.append(dict(reason='trace_budget_exhausted',remaining=len(queue)))
    groups={}
    for ref in refs:groups.setdefault(root(('terminal',ref)),[]).append(ref)
    for record in traces:
        record['physical_members']=sorted(groups.get(root(tuple(record['origin'])),[]))
    return dict(complete=not unresolved,physical_groups=sorted(sorted(g) for g in groups.values()),
                branches=[dict(kind=k[1],point=list(k[2:]),arms=[list(a) for a in arms])
                          for k,arms in branches.items()],traces=traces,unresolved=unresolved,
                observed_route_edges=len(edges),network_mutation_authorized=False,
                measured_filled_node_policy=measured_filled_junctions,
                measured_node_scope='Only arriving supplied-terminal routes; unobserved outgoing branches not inferred')
