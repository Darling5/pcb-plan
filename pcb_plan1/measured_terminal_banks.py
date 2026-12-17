"""Scale-observed frame/lead inventory, independent of OCR and existing pins.

An ink endpoint is a proposal, not an electrical terminal. IDs, names and net
membership need separate source-word/ownership verification before commitment.
"""
import math
from collections import Counter

import numpy as np


def _runs(values):
    xs=np.flatnonzero(values)
    return [r for r in np.split(xs,np.flatnonzero(np.diff(xs)>1)+1) if len(r)]


def _wall(mask,edge,start,stop,vertical,radius):
    size=mask.shape[1] if vertical else mask.shape[0]
    low=max(0,math.floor(edge)-radius);high=min(size,math.ceil(edge)+radius+1)
    crop=mask[start:stop,low:high] if vertical else mask[low:high,start:stop].T
    if not crop.size:return None
    support=crop.mean(axis=0);groups=_runs(support>=.9)
    if not groups:return None
    groups.sort(key=lambda g:abs(float(np.mean(g)+low)-edge))
    if len(groups)>1 and abs(abs(float(np.mean(groups[0])+low)-edge)-abs(float(np.mean(groups[1])+low)-edge))<1:return None
    chosen=groups[0]+low
    return [int(chosen[0]),int(chosen[-1])+1]


def measured_frame(mask,box):
    if len(box)!=4 or any(type(x) not in (int,float) or not math.isfinite(x) for x in box):return None
    a,b,c,d=box;h,w=mask.shape
    if not 0<a<c<w-1 or not 0<b<d<h-1 or min(c-a,d-b)<6:return None
    radius=max(2,math.ceil(min(c-a,d-b)/20));radius=min(radius,16)
    y1,y2=math.ceil(b)+radius,math.floor(d)-radius;x1,x2=math.ceil(a)+radius,math.floor(c)-radius
    if not y1<y2 or not x1<x2:return None
    walls=dict(left=_wall(mask,a,y1,y2,True,radius),right=_wall(mask,c,y1,y2,True,radius),
               top=_wall(mask,b,x1,x2,False,radius),bottom=_wall(mask,d,x1,x2,False,radius))
    if any(v is None for v in walls.values()):return None
    if walls['left'][1]>=walls['right'][0] or walls['top'][1]>=walls['bottom'][0]:return None
    for x in [walls['left'],walls['right']]:
        for y in [walls['top'],walls['bottom']]:
            if not mask[y[0]:y[1],x[0]:x[1]].any():return None
    stroke=float(np.median([b-a for a,b in walls.values()]))
    return dict(walls=walls,stroke_width=stroke,frame_observed=True)


def _side_leads(mask,frame,side):
    walls=frame['walls'];stroke=frame['stroke_width'];vertical=side in ('top','bottom')
    if vertical:
        transposed=dict(left=walls['top'],right=walls['bottom'],top=walls['left'],bottom=walls['right'])
        local=dict(frame,walls=transposed)
        rows=_side_leads(mask.T,local,'left' if side=='top' else 'right')
        return [dict(row,side=side,point=[row['point'][1],row['point'][0]]) for row in rows]
    left=side=='left';edge=walls[side][0] if left else walls[side][1]
    # Follow the actual stroke to whitespace, not a fraction of the body size.
    # Long neutral wires remain unresolved ink endpoints, never contacts.
    start,stop=(0,edge) if left else (edge,mask.shape[1])
    if stop-start<max(2,3*stroke):return []
    first=walls['top'][1];last=walls['bottom'][0];rows=[]
    for y in range(first,last):
        values=mask[y,start:stop]
        if not values[-1 if left else 0]:continue
        absent=np.flatnonzero(~values[::-1] if left else ~values)
        length=int(absent[0]) if len(absent) else len(values)
        if length<max(2,3*stroke) or length==len(values):continue
        tip=stop-length if left else start+length-1
        rows.append((y,length,tip))
    bands=[]
    for row in rows:
        if not bands or row[0]>bands[-1][-1][0]+1:bands.append([])
        bands[-1].append(row)
    result=[]
    for band in bands:
        if len(band)>max(3,5*stroke):continue
        strength=max(row[1] for row in band);supported=[row for row in band if row[1]>=strength-stroke]
        point=[float(min(row[2] for row in supported) if left else max(row[2] for row in supported)),float(np.median([row[0] for row in supported]))]
        result.append(dict(side=side,point=point,observed_length=float(strength),observed_thickness=len(band),
                           point_kind='bounded_ink_endpoint',electrical_contact_authorized=False))
    return result


def observe_terminal_banks(rgb,bodies,*,max_bodies=64,max_slots=2048):
    for value,maximum in [(max_bodies,256),(max_slots,8192)]:
        if type(value) is not int or not 1<=value<=maximum:raise ValueError('Bounded terminal inventory budgets required')
    p=np.asarray(rgb).astype(np.int16);red=(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>90)
    neutral=(p.max(2)-p.min(2)<=25)&(p.max(2)<160)
    report=dict(bodies=[],rejected=[],deferred=[],slots=0,identities_inferred=False,electrical_changes_authorized=False)
    for body in bodies:
        if body.get('type')!='box':continue
        if len(report['bodies'])>=max_bodies:report['deferred'].append(dict(component=body['designator'],reason='body_budget'));continue
        box=body['bbox']
        frame=None
        for family,ink in [('red',red),('neutral',neutral)]:
            frame=measured_frame(ink,box)
            if frame is not None:break
        if frame is None:report['rejected'].append(dict(component=body['designator'],reason='frame_not_observed'));continue
        banks=[]
        for side in ['left','right','top','bottom']:
            slots=_side_leads(ink,frame,side)
            if not slots:continue
            if report['slots']+len(slots)>max_slots:
                report['deferred'].append(dict(component=body['designator'],side=side,reason='slot_budget'));continue
            ys=sorted(row['point'][1 if side in ('left','right') else 0] for row in slots);gaps=np.diff(ys)
            pitch=float(np.median(gaps)) if len(gaps) else None
            regular=(len(slots)>=3 and pitch>=3*frame['stroke_width'] and
                     float(np.mean(np.abs(gaps/pitch-np.round(gaps/pitch))<=.15))>=.85)
            banks.append(dict(side=side,slots=slots,pitch=pitch,regular=regular));report['slots']+=len(slots)
        report['bodies'].append(dict(component=body['designator'],bbox=list(box),ink_family=family,frame=frame,banks=banks,
            electrical_contact_authorized=False,limitation='Neutral ink may include a connected wire; endpoint identity remains unresolved.'))
    return report
