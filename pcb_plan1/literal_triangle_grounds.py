"""Recover missing grounds from a complete triangle/stem and literal label."""
import copy
import math
import cv2
import numpy as np

from .segment import _iou
from .triangle_ground import triangle_ground_candidates


def label_window(candidate):
    a,b,c,d=candidate['bbox'];x,y=candidate['base_center'];w=candidate['width'];dx,dy=candidate['outward']
    if dy<0:return [x-1.7*w,d+2,x+1.7*w,d+2.1*w],(0,)
    if dy>0:return [x-1.7*w,b-2.1*w,x+1.7*w,b-2],(0,)
    if dx<0:return [c+2,y-1.7*w,c+2.1*w,y+1.7*w],(1,3)
    return [a-2.1*w,y-1.7*w,a-2,y+1.7*w],(1,3)


def literal_ground(readings):
    return len(readings)==2 and all(len(v)==1 and v[0].get('text')=='GND' and
        isinstance(v[0].get('score'),(int,float)) and math.isfinite(v[0]['score']) and .9<=v[0]['score']<=1 for v in readings)


def horizontal_text_window(candidate):
    """Horizontal lettering can sit beside a sideways ground triangle."""
    a, _, c, _ = candidate['bbox']
    _, y = candidate['base_center']
    width = candidate['width']
    dx, _ = candidate['outward']
    left, right = (c + 1, c + 1 + 2.65 * width) if dx < 0 else (a - 1 - 2.65 * width, a - 1)
    return [left, y - .8 * width, right, y + .8 * width]


def lateral_label_window(candidate, detections):
    """A unique existing literal label beside the triangle, away from its stem."""
    a,b,c,d=candidate['bbox']; width=candidate['width']
    dx,dy=candidate['outward']; cx,cy=(a+c)/2,(b+d)/2
    matches=[]
    for item in detections:
        anchor=item.get('text_anchor') or {}
        if item.get('type')!='gnd' or item.get('pins') or anchor.get('text')!='GND':continue
        score=anchor.get('score',0)
        if not isinstance(score,(int,float)) or not math.isfinite(score) or score<.9:continue
        box=anchor.get('bbox',[])
        if len(box)!=4:continue
        left,top,right,bottom=box; tx,ty=(left+right)/2,(top+bottom)/2
        along=(tx-cx)*dx+(ty-cy)*dy
        gap=max(a-right,left-c,0) if dy else max(b-bottom,top-d,0)
        overlap=min(d,bottom)-max(b,top) if dy else min(c,right)-max(a,left)
        # OCR padding may overlap the triangle although the label centre is
        # outside it. Bound that overlap; never accept a label centred in-body.
        lateral_center=tx if dy else ty
        low,high=(a,c) if dy else (b,d)
        start,end=(left,right) if dy else (top,bottom)
        padded_overlap=(gap==0 and (lateral_center<low or lateral_center>high)
                        and min(high,end)-max(low,start)<=.75*width)
        if (0<gap<=2*width or padded_overlap) and overlap>0 and abs(along)<=width:
            matches.append(([left-2,top-2,right+2,bottom+2],(0,) if dy else (1,3)))
    return matches[0] if len(matches)==1 else None


def recover_literal_grounds(detections,rgb,ocr):
    report=dict(added=[],refined=[],rejected=[],transaction_aborted=False)
    candidates=triangle_ground_candidates(rgb)
    if len(candidates)>64:return detections,dict(**report,budget_exceeded=True)
    lateral_windows=[lateral_label_window(c,detections) for c in candidates]
    result=copy.deepcopy(detections)
    try:
        for candidate in candidates:
            if any(d['type']!='gnd' and _iou(candidate['bbox'],d['bbox'])>.2 for d in result):
                continue
            if any(d['type']=='gnd' and (_iou(candidate['bbox'],d['bbox'])>.2 or
                any(math.dist(candidate['contact'],p['point'])<=5 for p in d.get('pins',[]))) for d in result):continue
            lateral=lateral_label_window(candidate,result)
            if lateral and sum(window==lateral for window in lateral_windows)!=1:
                report['rejected'].append(dict(point=candidate['contact'],reason='ambiguous_lateral_triangle_owner'))
                continue
            bounds,turns=lateral or label_window(candidate);a,b,c,d=[round(v) for v in bounds]
            if not 0<=a<c<=rgb.shape[1] or not 0<=b<d<=rgb.shape[0]:continue
            poses=[]
            for turn in turns:
                patch=np.rot90(rgb[b:d,a:c],turn).copy()
                views=[ocr._read(cv2.resize(patch,None,fx=4,fy=4,interpolation=m)) for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST)]
                poses.append(views)
            if not lateral and candidate['outward'][0] and not any(literal_ground(v) for v in poses):
                left, top, right, bottom = map(round, horizontal_text_window(candidate))
                if 0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]:
                    patch = rgb[top:bottom, left:right]
                    views = [ocr._read(cv2.resize(patch, None, fx=4, fy=4, interpolation=mode))
                             for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST)]
                    poses.append(views)
                    if literal_ground(views):
                        a, b, c, d = left, top, right, bottom
            if not any(literal_ground(v) for v in poses):continue
            owners=[i for i,item in enumerate(result) if item['type']=='gnd' and
                    a<=(item['bbox'][0]+item['bbox'][2])/2<=c and b<=(item['bbox'][1]+item['bbox'][3])/2<=d]
            if len(owners)>1:
                report['rejected'].append(dict(point=candidate['contact'],reason='ambiguous_label_owner'));continue
            index=10001
            while '∅'+str(index) in {x['designator'] for x in result}:index+=1
            cid=result[owners[0]]['designator'] if owners else '∅'+str(index)
            box=candidate['bbox'];dx,dy=candidate['outward']
            item=dict(designator=cid,type='gnd',name=cid,value='GND',bbox=box,
                centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],orientation='horizontal' if dx else 'vertical',score=.9,
                pins=[dict(number='1',name='Pin1',point=candidate['contact'])],
                text_anchor=dict(text='GND',bbox=[a,b,c,d],score=.9),literal_triangle_evidence=True)
            if owners:result[owners[0]]={**result[owners[0]],**item}
            else:result.append(item)
            report['refined' if owners else 'added'].append(dict(
                component=cid, point=candidate['contact'], outward=candidate['outward'], readings=poses))
    except Exception as error:
        return detections,dict(added=[],rejected=[],transaction_aborted=True,error_type=type(error).__name__)
    return result,report
