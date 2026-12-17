"""Observe frame-like source regions; never infer devices or terminals."""
import hashlib
import math
import cv2
import numpy as np
from .measured_terminal_banks import measured_frame


def source_frame_masks(rgb):
    p=np.asarray(rgb).astype(np.int16);lo=p.min(2);hi=p.max(2)
    return dict(neutral=(hi-lo<=25)&(hi<160),
        red=(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>90),
        blue=(p[:,:,2]>p[:,:,0]+25)&(p[:,:,2]>p[:,:,1]+20)&(lo<160),
        teal=(p[:,:,1]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,0]+20)&(lo<160),
        green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+20)&(lo<160))


def _bands(values):
    ix=np.flatnonzero(values)
    return [a for a in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1) if len(a)]


def wall_continuations(mask,frame):
    """Count connected outward ink near walls, not remote wire endpoints."""
    walls=frame['walls'];stroke=frame['stroke_width'];reach=max(3,math.ceil(3*stroke));margin=max(2,math.ceil(2*stroke));events=[]
    for side in ['left','right','top','bottom']:
        vertical=side in ['top','bottom'];ink=mask.T if vertical else mask
        ww=dict(left=walls['top'],right=walls['bottom'],top=walls['left'],bottom=walls['right']) if vertical else walls
        local='left' if side in ['left','top'] else 'right';edge=ww[local][0 if local=='left' else 1]
        start,stop=(edge-reach,edge) if local=='left' else (edge,edge+reach)
        first,last=ww['top'][1]+margin,ww['bottom'][0]-margin
        if not 0<=start<stop<=ink.shape[1] or not 0<=first<last<=ink.shape[0]:continue
        supported=ink[first:last,start:stop].all(axis=1)
        for band in _bands(supported):
            if len(band)>max(3,5*stroke):continue
            along=float(np.mean(band)+first);point=[along,float(edge)] if vertical else [float(edge),along]
            events.append(dict(side=side,point=point,kind='wall_ink_continuation',electrical_terminal_authorized=False))
    return events


def _iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    total=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/total if total else 0


def observe_source_frames(rgb,hints=(),*,max_frames=128):
    if type(max_frames) is not int or not 1<=max_frames<=512:raise ValueError('Bounded frame budget required')
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('Source RGB uint8 pixels required')
    valid_hints=[]
    for hint in hints:
        box=hint.get('bbox')
        if isinstance(box,(list,tuple)) and len(box)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in box) and box[0]<box[2] and box[1]<box[3]:valid_hints.append(box)
    if len(valid_hints)>1024:raise ValueError('Bounded neural region hints required')
    report=dict(regions=[],deferred=[],rejected_without_three_continuations=0,classification_required=True,
                identities_inferred=False,electrical_contacts_authorized=False,source_pixels_modified=False,
                image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    found={};h,w=rgb.shape[:2];masks=source_frame_masks(rgb)
    all_ink=np.logical_or.reduce(list(masks.values()));masks['mixed']=all_ink
    for family,mask in masks.items():
        if not mask.any():continue
        ink=mask.astype(np.uint8)
        # Opening only proposes structural cycles. Fresh measurements below
        # always use the complete original mask, never the filtered image.
        for length in [9,25,65,129]:
            if length>max(h,w):continue
            horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,length),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((length,1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            structural=horizontal|vertical
            if np.any(structural&~ink):raise AssertionError('Structural proposal introduced source ink')
            contours,_=cv2.findContours(structural,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                perimeter=cv2.arcLength(contour,True)
                if perimeter<24:continue
                poly=cv2.approxPolyDP(contour,.005*perimeter,True)
                if len(poly)!=4 or not cv2.isContourConvex(poly):continue
                x,y,width,height=cv2.boundingRect(poly)
                if min(width,height)<8:continue
                if abs(cv2.contourArea(poly)-(width-1)*(height-1))>max(width+height,.025*(width-1)*(height-1)):continue
                frame=measured_frame(mask,[x,y,x+width-1,y+height-1])
                if frame is None:continue
                walls=frame['walls'];key=tuple(tuple(walls[k]) for k in ['left','right','top','bottom'])
                if key in found:
                    if family not in found[key]['ink_families']:found[key]['ink_families'].append(family)
                    continue
                # Coloured leads can continue into a differently coloured
                # wire. Observe original ink continuity without assigning any
                # terminal identity or making a net-merge decision.
                crossings=wall_continuations(all_ink,frame)
                if len(crossings)<3:report['rejected_without_three_continuations']+=1;continue
                box=[(walls['left'][0]+walls['left'][1]-1)/2,(walls['top'][0]+walls['top'][1]-1)/2,
                     (walls['right'][0]+walls['right'][1]-1)/2,(walls['bottom'][0]+walls['bottom'][1]-1)/2]
                supported=sum(_iou(box,b)>=.2 for b in valid_hints)
                found[key]=dict(bbox=box,ink_family=family,ink_families=[family],frame=frame,continuations=crossings,
                    model_hint_support_count=supported,model_supported=supported>0,category=None,
                    reference=None,electrical_contacts_authorized=False)
    ordered=sorted(found.values(),key=lambda b:(-bool(b['model_supported']),-len(b['continuations']),-(b['bbox'][2]-b['bbox'][0])*(b['bbox'][3]-b['bbox'][1]),tuple(b['bbox']),b['ink_family']))
    report['regions']=ordered[:max_frames]
    if len(ordered)>max_frames:report['deferred'].append(dict(reason='frame_budget',count=len(ordered)-max_frames))
    return report
