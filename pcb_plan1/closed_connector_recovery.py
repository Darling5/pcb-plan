"""Image-read dual-row connectors with a separately verified symbol catalogue."""
import copy
import math
import re
import cv2
import numpy as np

from .connector_library_match import load_templates,match_observed_contacts
from .pin_bank_numbers import agreed_number
from .power import _red_mask
from .unanchored_boxes import discover_unanchored_boxes


def mount_consensus(readings):
    if len(readings)!=4:return None
    words={r.get('text') for r in readings}
    if len(words)!=1:return None
    token=next(iter(words))
    if not isinstance(token,str) or not re.fullmatch(r'[A-Z][A-Z0-9]{0,3}',token):return None
    scores=[r.get('score',0) for r in readings]
    if not all(isinstance(s,(int,float)) and math.isfinite(s) and 0<=s<=1 for s in scores):return None
    if sum(s>=.9 for s in scores)<3 or min(max(scores[:2]),max(scores[2:]))<.9:return None
    return token


def isolated_mount_patch(rgb,bounds):
    a,b,c,d=bounds
    if not 0<=a<c<=rgb.shape[1] or not 0<=b<d<=rgb.shape[0]:return None
    patch=rgb[b:d,a:c].copy();mask=_red_mask(patch).astype('uint8')
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    keep=[i for i,(x,y,w,h,area) in enumerate(stats[1:],1) if area>=3 and x>0 and y>0
          and x+w<mask.shape[1] and y+h<mask.shape[0]]
    if not keep:return None
    patch[~np.isin(labels,keep)]=255
    return patch


def _views(patch,turns=(0,)):
    result=[]
    for turn in turns:
        view=np.rot90(patch,turn).copy()
        view=cv2.copyMakeBorder(view,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
        result.extend(cv2.resize(view,None,fx=4,fy=4,interpolation=m) for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST))
    return result


def recover_closed_connectors(detections,rgb,ocr,library_path):
    templates=load_templates(library_path)
    report=dict(added=[],rejected=[],transaction_aborted=False)
    candidates=[p for p in discover_unanchored_boxes(rgb,detections,min_side=40)['proposals']
                if len(p['complete_leads']['left'])==len(p['complete_leads']['right'])>=3
                and len(p['complete_leads']['bottom'])==1 and not p['complete_leads']['top']]
    if len(candidates)>16 or sum(sum(map(len,p['complete_leads'].values())) for p in candidates)>128:
        return detections,dict(**report,budget_exceeded=True)
    additions=[]
    try:
        for p in candidates:
            a,b,c,d=p['bbox'];rows=len(p['complete_leads']['left'])
            window=[max(0,math.floor(a)-80),max(0,math.floor(b)-72),min(rgb.shape[1],math.ceil(c)+80),math.floor(b)]
            left,top,right,bottom=window;patch=rgb[top:bottom,left:right]
            if not patch.size:continue
            readings=[ocr._read(cv2.resize(patch,None,fx=3,fy=3,interpolation=m)) for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST)]
            references=[{w['text'] for w in v if w['score']>=.9 and re.fullmatch(r'J[0-9]{1,3}',w['text'])} for v in readings]
            if len(references[0])!=1 or references[0]!=references[1]:continue
            cid=next(iter(references[0]))
            if cid in {x['designator'] for x in detections+additions}:continue
            models=[w for w in readings[0] if w['score']>=.9 and re.search(r'2[x×]'+str(rows)+r'$',w['text'])]
            if len(models)!=1:continue
            x,y,z,w=models[0]['bbox'];bounds=[math.floor(left+x/3)-2,math.floor(top+y/3)-2,
                                            math.ceil(left+z/3)+2,math.ceil(top+w/3)+2]
            x,y,z,w=bounds
            if not 0<=x<z<=rgb.shape[1] or not 0<=y<w<=rgb.shape[0]:continue
            model_reads=ocr.recognize_symbol_views(_views(rgb[y:w,x:z]))
            if len(model_reads)!=2 or any(not math.isfinite(r['score']) or not .9<=r['score']<=1 for r in model_reads):continue
            model=model_reads[0]['text']
            if model!=model_reads[1]['text'] or not re.search(r'2[x×]'+str(rows)+r'$',model):continue
            contacts=[];jobs=[]
            for side in ('left','right'):
                points=p['complete_leads'][side];pitch=float(np.median(np.diff([q[1] for q in points])))
                if not 8<=pitch<=64:raise ValueError('Unsupported row pitch')
                for x,y in points:
                    lo,hi=(round(x),round(a)-2) if side=='left' else (round(c)+2,round(x)+1)
                    up,down=round(y-.85*pitch),round(y)-1
                    if not 0<=lo<hi<=rgb.shape[1] or not 0<=up<down<=rgb.shape[0]:raise ValueError('Truncated pin text')
                    patch=rgb[up:down,lo:hi].copy();patch[~_red_mask(patch)]=255
                    contacts.append(dict(point=[x,y]));jobs.extend(_views(patch))
            numeric=ocr.recognize_symbol_views(jobs)
            if len(numeric)!=len(contacts)*2:raise ValueError('Numeric reading count')
            for i,contact in enumerate(contacts):contact['number']=agreed_number(numeric[2*i:2*i+2])
            if any(r['number'] is None for r in contacts):continue
            x,y=p['complete_leads']['bottom'][0]
            patch=isolated_mount_patch(rgb,[math.floor(a)-10,math.ceil(d)+2,math.floor(x)-2,math.ceil(y)+4])
            if patch is None:continue
            mount_reads=ocr.recognize_symbol_views(_views(patch,(1,3)));mount=mount_consensus(mount_reads)
            if mount is None:continue
            contacts.append(dict(number=mount,point=[x,y]))
            matched=match_observed_contacts(contacts,templates)
            if not matched['accepted']:
                report['rejected'].append(dict(reference=cid,reason=matched['reason']));continue
            additions.append(dict(designator=cid,type='box',name=model,value=None,bbox=list(p['bbox']),
                centre=[(a+c)/2,(b+d)/2],orientation='box',score=.9,
                text_anchor=dict(text=cid,bbox=window,score=.9),pins=matched['pins'],
                closed_connector_library_evidence=True,matched_symbol=matched['model']))
    except Exception as error:
        report.update(transaction_aborted=True,error_type=type(error).__name__)
        return detections,report
    report['added']=[p['designator'] for p in additions]
    return copy.deepcopy(detections)+additions,report
