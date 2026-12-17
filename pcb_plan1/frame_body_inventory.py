"""Geometry-first rectangular body proposals without designator/model gating.

These are unclassified regions. A repeated lead bank is evidence of a symbol,
not proof of its device category, identity, or electrical terminal locations.
"""
import cv2
import numpy as np
from .measured_terminal_banks import measured_frame,_side_leads


def observe_frame_bodies(rgb,*,max_frames=256):
    if type(max_frames) is not int or not 1<=max_frames<=1024:raise ValueError('Bounded frame budget required')
    p=np.asarray(rgb).astype(np.int16);h,w=p.shape[:2]
    masks=[('red',(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>90)),
           ('neutral',(p.max(2)-p.min(2)<=25)&(p.max(2)<160))]
    result=dict(bodies=[],deferred=[],classification_required=True,electrical_changes=False,reference_loaded=False)
    for family,ink in masks:
        contours,_=cv2.findContours(ink.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        rectangles=[]
        for contour in contours:
            perimeter=cv2.arcLength(contour,True)
            if perimeter<24:continue
            polygon=cv2.approxPolyDP(contour,.005*perimeter,True)
            if len(polygon)!=4 or not cv2.isContourConvex(polygon):continue
            x,y,b,a=cv2.boundingRect(polygon)
            if min(a,b)<8:continue
            # The inner contour cuts each one-pixel corner diagonally. Allow
            # its perimeter-sized area loss; the four measured walls validate
            # the rectangle itself below, independently of this contour fit.
            if abs(cv2.contourArea(polygon)-(a-1)*(b-1))>max(a+b,.025*(a-1)*(b-1)):continue
            rectangles.append([x,y,x+b-1,y+a-1])
        rectangles.sort(key=lambda b:-(b[2]-b[0])*(b[3]-b[1]))
        for box in rectangles:
            if len(result['bodies'])>=max_frames:
                result['deferred'].append(dict(reason='body_budget',ink_family=family));break
            frame=measured_frame(ink,box)
            if frame is None:continue
            walls=frame['walls'];stroke=frame['stroke_width']
            bbox=[(walls['left'][0]+walls['left'][1]-1)/2,(walls['top'][0]+walls['top'][1]-1)/2,
                  (walls['right'][0]+walls['right'][1]-1)/2,(walls['bottom'][0]+walls['bottom'][1]-1)/2]
            # Sheet frames can have regularly spaced drawing-grid ticks. A
            # border surrounding nearly the whole canvas is not an IC body.
            if bbox[0]<.05*w and bbox[1]<.05*h and bbox[2]>.95*w and bbox[3]>.95*h:continue
            if any(max(abs(a-b) for a,b in zip(bbox,old['bbox']))<=stroke for old in result['bodies']):continue
            banks=[]
            for side in ['left','right','top','bottom']:
                slots=_side_leads(ink,frame,side)
                axis=1 if side in ['left','right'] else 0
                values=sorted(s['point'][axis] for s in slots);gaps=np.diff(values)
                pitch=float(np.median(gaps)) if len(gaps) else 0
                regular=len(slots)>=3 and pitch>=3*stroke and float(np.mean(abs(gaps/pitch-np.round(gaps/pitch))<=.15))>=.85
                if slots:banks.append(dict(side=side,slots=slots,pitch=pitch or None,regular=bool(regular)))
            if not any(b['regular'] for b in banks):continue
            result['bodies'].append(dict(bbox=bbox,frame=frame,banks=banks,ink_family=family,
                category=None,designator=None,identity_required=True,electrical_contacts_authorized=False))
    return result
