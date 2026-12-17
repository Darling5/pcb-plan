"""Literal voltage identity bound to complete T geometry and observed conductor ink."""
import copy
import math
import re

import cv2
import numpy as np

from .observed_passive_contacts import _stem, _outside_contact, _binary
from .power import voltage_body_candidates, classify_power_label
from .segment import ink_mask
from .voltage_recovery import _transform_bounds


def classify_literal_voltage(token):
    if not isinstance(token,str):return None
    return 'v' if (classify_power_label(token)=='v' or token.upper() == 'VBUS' or
                   re.fullmatch(r'[+-]?[Vv][0-9]+(?:[.,][0-9]+)?',token)) else None


def _overlap(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def _read_exterior_voltage_label(rgb,body,ocr):
    """Exclude the T itself so it cannot be read as part of the voltage word."""
    height,width=rgb.shape[:2];rotation=body['rotation'];view=np.rot90(rgb,rotation)
    a,b,c,d=_transform_bounds(body['bbox'],width,height,rotation);span=max(c-a,d-b)
    left,top=max(0,math.floor(a-2*span)),max(0,math.floor(b-2*span))
    right,bottom=min(view.shape[1],math.ceil(c+2*span)),math.floor(b)
    if right<=left or bottom<=top:return dict(views=[],agreed_label=None)
    patch=np.ascontiguousarray(view[top:bottom,left:right]);records=[];labels=[]
    for name,interpolation in [('cubic',cv2.INTER_CUBIC),('nearest',cv2.INTER_NEAREST)]:
        words=[];eligible=[]
        for word in ocr._read(cv2.resize(patch,None,fx=3,fy=3,interpolation=interpolation)):
            x,y,z,w=word['bbox'];box=[left+x/3,top+y/3,left+z/3,top+w/3];score=word.get('score',0)
            valid=(isinstance(score,(int,float)) and math.isfinite(score) and .95<=score<=1
                   and top<=box[1]<box[3]<=b and a-span<=(box[0]+box[2])/2<=c+span
                   and classify_literal_voltage(word.get('text'))=='v')
            words.append(dict(word,bbox=_transform_bounds(box,width,height,rotation,restore=True),eligible=valid))
            if valid:eligible.append(word['text'])
        records.append(dict(view=name,texts=words,eligible_labels=eligible));labels.append(eligible)
    label=labels[0][0] if len(labels[0])==1 and labels[0]==labels[1] else None
    return dict(views=records,agreed_label=label,rotation=rotation)


def recover_observed_voltages(detections,rgb,ocr,conductor_mask,*,max_candidates=32):
    """No aliases or guessed text. Components/pins are one atomic observed plan."""
    if type(max_candidates) is not int or not 1<=max_candidates<=64:
        raise ValueError('Voltage observation requires a bounded candidate budget')
    conductor_mask=_binary(rgb,conductor_mask)
    if (conductor_mask&~ink_mask(rgb).astype(bool)).any():
        raise ValueError('Conductor evidence adds unobserved ink')
    result=copy.deepcopy(detections);report=dict(added=[],rejected=[],observations=[],logical_aliases_merged=False)
    p=rgb.astype(np.int16);red=(p[:,:,0]>np.maximum(p[:,:,1],p[:,:,2])+25)&(p[:,:,0]>90)
    _,labels,stats,_=cv2.connectedComponentsWithStats(red.astype(np.uint8),8)
    bodies=voltage_body_candidates(rgb,observed_body_mask=red)
    boxes=[d.get('output_bbox') or d['bbox'] for d in detections]
    bodies=[b for b in bodies if not any(_overlap(b['bbox'],box) for box in boxes)]
    if len(bodies)>max_candidates:return result,dict(report,budget_exceeded=True)
    plans=[]
    for body in bodies:
        x,y,right,bottom=body['bbox'];rotation=body['rotation'];vertical=rotation in (0,2)
        view=np.rot90(red[y:bottom,x:right],rotation)
        bars=np.flatnonzero(view.sum(1)>=.7*view.shape[1])
        if not len(bars):continue
        center=float(np.median(bars));direction=(1,-1,-1,1)[rotation]
        boundary=(y+center if rotation==0 else x+(right-x-1-center) if rotation==1 else
                  y+(bottom-y-1-center) if rotation==2 else x+center)
        width=view.shape[1];sample=(round(boundary),round((x+right-1)/2)) if vertical else (
                                  round((y+bottom-1)/2),round(boundary))
        label=int(labels[sample]);model=_stem(labels,stats,label,vertical,boundary,direction,width) if label else None
        if model is None or not _outside_contact(rgb,red,np.asarray(conductor_mask,dtype=bool),
                                                model['point'],vertical,direction):
            report['rejected'].append(dict(bbox=body['bbox'],reason='unobserved_conductor_contact'));continue
        reading=_read_exterior_voltage_label(rgb,body,ocr)
        literal=reading['agreed_label']
        if literal is None:
            report['rejected'].append(dict(bbox=body['bbox'],reason='literal_label_conflict',views=reading));continue
        # Two crop views share an OCR engine; confidence/geometry are evidence,
        # not an assertion of independent ground truth.
        chosen=[]
        for row in reading['views']:
            words=[w for w in row['texts'] if w.get('eligible') and w['text']==literal]
            if len(words)!=1 or words[0]['score']<.95:break
            chosen.append(words[0])
        if len(chosen)!=2:continue
        first,second=chosen
        centers=lambda w:((w['bbox'][0]+w['bbox'][2])/2,(w['bbox'][1]+w['bbox'][3])/2)
        if math.dist(centers(first),centers(second))>3:continue
        contact_model=dict(kind='observed_voltage_contacts',body_bbox=body['bbox'],
            center=[(x+right)/2,(y+bottom)/2],orientation='v' if vertical else 'h',contacts=[model['point']],
            side=('bottom','left','top','right')[rotation],
            stem_evidence=[model],ink_channel=0,network_mutation_authorized=False)
        plans.append(dict(value=literal,model=contact_model,label=first,reading=reading,
                          confidence=min(first['score'],second['score'])))
    # A caption cannot lend identity to two bodies, even if it repeats the same
    # legal voltage word. Keep these as unresolved observations.
    for plan in sorted(plans,key=lambda p:(p['model']['body_bbox'][1],p['model']['body_bbox'][0])):
        label=plan['label'];center=((label['bbox'][0]+label['bbox'][2])/2,(label['bbox'][1]+label['bbox'][3])/2)
        if sum(math.dist(center,((p['label']['bbox'][0]+p['label']['bbox'][2])/2,
                                 (p['label']['bbox'][1]+p['label']['bbox'][3])/2))<=3 for p in plans)!=1:
            report['rejected'].append(dict(bbox=plan['model']['body_bbox'],reason='shared_text_owner'));continue
        used={d.get('designator') for d in result};serial=10001
        while f'∅{serial}' in used:serial+=1
        cid=f'∅{serial}';m=plan['model'];point=m['contacts'][0]
        result.append(dict(designator=cid,type='v',name=None,value=plan['value'],bbox=list(m['body_bbox']),
            output_bbox=list(m['body_bbox']),centre=m['center'],orientation=m['orientation'],score=plan['confidence'],
            text_anchor=label,pins=[dict(number='1',name='Pin1',point=list(point))],power_tip=list(point),
            observed_passive_contacts=m,visible_passive_pins=True))
        report['added'].append(cid);report['observations'].append(dict(component=cid,**plan))
    return result,report
