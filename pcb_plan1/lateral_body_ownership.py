"""Literal side references and models may own a measured, lead-backed IC body."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .box_reference_review import reference_key
from .ic_model_review import model_like, near_anchor
from .power import _red_mask
from .segment import find_rectangles, split_wires, _rectangle_red_coverage
from .visible_ic_pins import _horizontal_leads, credible_reference_position, NUMBER
from .topology import project


def plans_for_side_references(rgb,texts,rectangles):
    red=_red_mask(rgb);plans=[]
    for box in rectangles:
        if _rectangle_red_coverage(red,box)<.95: continue
        swapped=[box[1],box[0],box[3],box[2]]
        banks=[_horizontal_leads(mask,bounds,side,require_complete=True)
               for mask,bounds in ((red,box),(red.T,swapped)) for side in ('left','right')]
        regular=False
        for bank in banks:
            gaps=np.diff(sorted(y for x,y in bank))
            if len(gaps)>=3 and np.median(gaps)>=5 and np.mean(abs(gaps-np.median(gaps))<=2)>=.75:
                regular=True
        if not regular: continue
        for t in texts:
            ref=reference_key(t.get('text'),allow_unit_suffix=True)
            if ref is None or not .9<=t.get('score',0)<=1: continue
            a,b,c,d=t['bbox'];cy=(b+d)/2
            if not box[1]<=cy<=box[3] or not credible_reference_position(box,t['bbox'],allow_lateral=True): continue
            side='left' if c<box[0] else 'right'
            reach=max(80,4*(c-a))
            bounds=[max(0,math.floor((a+c)/2-reach)),max(0,math.floor(b)-8),
                    min(rgb.shape[1],math.ceil((a+c)/2+reach)),min(rgb.shape[0],math.ceil(d+max(40,3*(d-b))))]
            if side=='left':bounds[2]=min(bounds[2],math.floor(box[0])-2)
            else:bounds[0]=max(bounds[0],math.ceil(box[2])+2)
            plans.append(dict(reference=ref,bbox=list(box),text_anchor=copy.deepcopy(t),
                              bounds=bounds,complete_lead_counts=list(map(len,banks))))
    unique=[]
    for p in plans:
        if not any(p['reference']==q['reference'] and max(abs(a-b) for a,b in zip(p['bbox'],q['bbox']))<=2 for q in unique):unique.append(p)
    refs=Counter(p['reference'] for p in unique)
    bodies=Counter(tuple(p['bbox']) for p in unique)
    return [p for p in unique if refs[p['reference']]==1 and bodies[tuple(p['bbox'])]==1]


def pin_number_anchor(red,box,anchor):
    a,b,c,d=box;segments=[]
    for side in ('left','right'):
        segments.extend([[[a if side=='left' else c,y],[x,y]]
                         for x,y in _horizontal_leads(red,box,side,require_complete=True)])
        swapped=[b,a,d,c]
        segments.extend([[[y,b if side=='left' else d],[y,x]]
                         for x,y in _horizontal_leads(red.T,swapped,side,require_complete=True)])
    x,y,z,w=anchor;centre=[(x+z)/2,(y+w)/2]
    return any(project(centre,line)[0]<=max(3,.75*min(z-x,w-y)) for line in segments)


def agree_side_model(plan,views):
    if len(views)!=2:return None
    item=dict(designator=plan['reference'],type='box',bbox=plan['bbox'],text_anchor=plan['text_anchor'])
    readings=[]
    centre=lambda t:[(t['bbox'][i]+t['bbox'][i+2])/2 for i in (0,1)]
    for view in views:
        refs=[t for t in view if reference_key(t.get('text'),allow_unit_suffix=True)==plan['reference']
              and .9<=t.get('score',0)<=1 and math.dist(centre(t),centre(plan['text_anchor']))<=3]
        if len(refs)!=1:return None
        models=[t for t in view if .9<=t.get('score',0)<=1
                and model_like(t.get('text',''),set()) and near_anchor(t,item)
                and (t['bbox'][2]<plan['bbox'][0] or t['bbox'][0]>plan['bbox'][2])]
        if len(models)!=1:return None
        readings.append(models[0])
    if readings[0]['text']!=readings[1]['text'] or math.dist(centre(readings[0]),centre(readings[1]))>3:return None
    return readings[0]['text']


def apply_side_claims(detections,claims,rgb):
    result=copy.deepcopy(detections);report=dict(committed=[],rejected=[])
    red=_red_mask(rgb)
    for claim in claims:
        ref=claim['reference'];a,b,c,d=claim['bbox'];remove=[];valid=True
        for i,item in enumerate(result):
            box=item['bbox'];x,y,z,w=box
            area=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
            contained=area/max(1,(z-x)*(w-y))>=.8
            if item.get('designator')==ref:
                # A previously emitted pin group cannot be silently reassigned.
                if item.get('pins'):valid=False;break
                if _rectangle_red_coverage(red,box)>=.95 and max(abs(v-u) for v,u in zip(box,claim['bbox']))>2:
                    valid=False;break
                remove.append(i)
            elif contained and item.get('type')=='box':
                token=item.get('designator','');anchor=item.get('text_anchor',{}).get('bbox')
                if (item.get('pins') or not NUMBER.fullmatch(token) or token.upper().startswith('U')
                        or anchor is None or not pin_number_anchor(red,claim['bbox'],anchor)):valid=False;break
                remove.append(i)
        if not valid:
            report['rejected'].append(dict(reference=ref,reason='existing_body_or_pin_conflict'));continue
        removed=[result[i]['designator'] for i in remove]
        result=[v for i,v in enumerate(result) if i not in remove]
        result.append(dict(designator=ref,type='box',bbox=claim['bbox'],centre=[(a+c)/2,(b+d)/2],
                           orientation='box',text_anchor=claim['text_anchor'],score=claim['text_anchor']['score'],
                           name=claim['model'],value=None,pins=[],reference_evidence='two_view_lateral_model_body'))
        report['committed'].append(dict(reference=ref,bbox=claim['bbox'],model=claim['model'],removed=removed,
                                      complete_lead_counts=claim['complete_lead_counts']))
    return result,report


def recover_lateral_bodies(detections,rgb,texts,reader,*,max_candidates=4):
    if type(max_candidates) is not int or not 0<=max_candidates<=8:raise ValueError('Invalid lateral body budget')
    red=_red_mask(rgb);rectangles=find_rectangles(split_wires(red.astype('uint8'),40,8)['segments'],40)
    plans=plans_for_side_references(rgb,texts,rectangles)
    report=dict(plans=plans,views=0,committed=[],rejected=[],budget_exceeded=len(plans)>max_candidates)
    if report['budget_exceeded'] or not plans:return copy.deepcopy(detections),report
    jobs=[]
    for p in plans:
        a,b,c,d=p['bounds'];patch=rgb[b:d,a:c]
        for method in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):jobs.append(cv2.resize(patch,None,fx=3,fy=3,interpolation=method))
    try:
        readings=reader(jobs)
        if len(readings)!=len(jobs):raise ValueError('Lateral OCR batch mismatch')
        views=[]
        for i,rows in enumerate(readings):
            a,b,_,_=plans[i//2]['bounds']
            views.append([dict(t,bbox=[t['bbox'][0]/3+a,t['bbox'][1]/3+b,t['bbox'][2]/3+a,t['bbox'][3]/3+b]) for t in rows])
        claims=[]
        for i,p in enumerate(plans):
            model=agree_side_model(p,views[2*i:2*i+2])
            if model is not None:claims.append(dict(p,model=model))
        result,decisions=apply_side_claims(detections,claims,rgb)
        report.update(decisions,views=len(jobs))
        return result,report
    except Exception as error:
        report['rejected'].append(dict(reason='ocr_review_failed',error_type=type(error).__name__))
        return copy.deepcopy(detections),report
