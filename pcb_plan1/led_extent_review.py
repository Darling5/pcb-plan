"""Separate measured LED core/emission arrows from attached axial lead ink."""
import copy
import math

import cv2
import numpy as np

from .hollow_led_geometry import hollow_led_body
from .led_geometry import visible_led_body
from .power import _red_mask


def measured_led_extent(rgb,box,centre,axis):
    model=visible_led_body(rgb,box)
    if model is None:model=hollow_led_body(rgb,box,owned_center=centre)
    if model is None or (1 if model['rotation']%2==0 else 0)!=axis:return None
    a,b,c,d=model['body_bbox']
    left,top=max(0,math.floor(box[0])-2),max(0,math.floor(box[1])-2)
    right,bottom=min(rgb.shape[1],math.ceil(box[2])+2),min(rgb.shape[0],math.ceil(box[3])+2)
    mask=_red_mask(rgb[top:bottom,left:right]).astype(np.uint8)
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    owners=set(np.unique(labels[max(0,b-top):d-top,max(0,a-left):c-left]))-{0}
    if len(owners)!=1:return None
    core_id=next(iter(owners));arrows=[];vectors=[]
    for index,(x,y,w,h,area) in enumerate(stats[1:],1):
        if index==core_id:continue
        if (area<8 or min(w,h)<4 or max(w,h)>2*max(c-a,d-b)
                or x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0]):return None
        yy,xx=np.nonzero(labels[y:y+h,x:x+w]==index)
        covariance=np.cov(np.array([xx,yy]))
        values,v=np.linalg.eigh(covariance);direction=v[:,-1]
        if values[-1]<1.5*max(values[0],1) or min(abs(direction))<.35:return None
        arrows.append([left+int(x),top+int(y),left+int(x+w),top+int(y+h)])
        vectors.append(direction)
    if len(arrows)!=2 or abs(float(np.dot(*vectors)))<.95:return None
    across=1-axis;mid=(model['body_bbox'][across]+model['body_bbox'][across+2])/2
    offsets=[(r[across]+r[across+2])/2-mid for r in arrows]
    if offsets[0]*offsets[1]<=0:return None
    core=labels==core_id
    profile=core.sum(axis=1 if axis==1 else 0)
    wide=np.flatnonzero(profile>max(3,.2*profile.max()))
    if not len(wide):return None
    shift=top if axis==1 else left
    first,last=int(wide[0])+shift,int(wide[-1])+shift+1
    body_start,body_end=model['body_bbox'][axis],model['body_bbox'][axis+2]
    margin=max(2,.25*min(c-a,d-b))
    if first<body_start-margin or last>body_end+margin:return None
    yy,xx=np.nonzero(core)
    axial=(yy+top) if axis==1 else (xx+left)
    lateral=(xx+left) if axis==1 else (yy+top)
    model_axis=sum(p['point'][1-axis] for p in model['pins'].values())/2
    removed=(axial<first)|(axial>=last)
    if np.any(np.abs(lateral[removed]-model_axis)>max(2,.1*(model['body_bbox'][across+2]-model['body_bbox'][across]))):return None
    start=min(first,*(r[axis] for r in arrows));end=max(last,*(r[axis+2] for r in arrows))
    if start<box[axis] or end>box[axis+2]:return None
    # Only a substantial lead overrun is eligible; do not jitter good boxes.
    if (box[axis+2]-box[axis])-(end-start)<body_end-body_start:return None
    candidate=list(box);candidate[axis]=start;candidate[axis+2]=end
    return dict(bbox=candidate,body_model=model,emission_arrows=arrows,
                measured_core_axis=[first,last],axis=axis)


def review_led_extents(output,rgb,origin,*,max_changes=4):
    result=copy.deepcopy(output);report={'changes':[],'rejected':[]}
    if not isinstance(max_changes,int) or isinstance(max_changes,bool) or not 0<=max_changes<=4:
        raise ValueError('LED extent budget must be an integer in [0,4]')
    if origin!=rgb.shape[0] or max_changes==0:return result,report
    plans=[]
    for cid,c in output['components'].items():
        group=output['pins'].get(cid,{})
        if c['type']!='led' or len(group)!=2 or {p.get('pinname') for p in group.values()}!={'K','A'}:continue
        points=[[p['point']['x'],origin-p['point']['y']] for p in group.values()]
        dx,dy=abs(points[0][0]-points[1][0]),abs(points[0][1]-points[1][1])
        axis=1 if dx<=2 and dy>=8 else 0 if dy<=2 and dx>=8 else None
        if axis is None:continue
        b=c['bbox'];box=[b[0],origin-b[3],b[2],origin-b[1]]
        model=measured_led_extent(rgb,box,np.mean(points,axis=0).tolist(),axis)
        if model is None:continue
        a,b,cx,d=model['bbox'];after=[a,origin-d,cx,origin-b]
        if any(other!=cid and min(after[2],v['bbox'][2])>max(after[0],v['bbox'][0]) and
               min(after[3],v['bbox'][3])>max(after[1],v['bbox'][1]) for other,v in output['components'].items()):continue
        plans.append(dict(component=cid,before=list(c['bbox']),after=after,evidence=model))
    if len(plans)>max_changes:
        report['rejected'].append({'reason':'led_extent_budget_exceeded'});return result,report
    for p in plans:
        result['components'][p['component']]['bbox']=p['after'];report['changes'].append(p)
    return result,report
