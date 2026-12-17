"""Bind visible model words to otherwise unnamed switches; no geometry edits."""
import copy
import math
from collections import Counter

import cv2

from .ic_model_review import model_like
from .segment import split_designator, classify_designator
from .passive_values import is_capacitance_value


def _confident(value):
    return (isinstance(value,(int,float)) and not isinstance(value,bool)
            and math.isfinite(value) and .9<=value<=1)


def recover_switch_model_words(items,texts,rgb,recognize,max_switches=8):
    result=copy.deepcopy(items)
    report=dict(accepted=[],rejected=[],views=0)
    if type(max_switches) is not int or not 1<=max_switches<=32:
        raise ValueError('Switch model budget must be an integer in [1,32]')
    if not callable(recognize):return result,report
    plans=[]
    for index,item in enumerate(items):
        ref=item.get('designator');anchor=item.get('text_anchor') or {}
        if (item.get('type')!='switch' or item.get('name') not in (None,'',ref)
                or not _confident(anchor.get('score'))):continue
        if str(anchor.get('text','')).strip().upper()!=str(ref).upper():continue
        box=anchor.get('bbox',[])
        if len(box)!=4:continue
        h=box[3]-box[1]
        if h<=0:continue
        choices=[]
        for ti,text in enumerate(texts):
            token=str(text.get('text','')).strip();b=text.get('bbox',[])
            if (len(b)!=4 or not _confident(text.get('score')) or not model_like(token,set())
                    or is_capacitance_value(token)
                    or classify_designator(split_designator(token)[0]) is not None):continue
            if not (.5*h<=(b[1]+b[3]-box[1]-box[3])/2<=2*h
                    and abs(b[0]-box[0])<=.75*h):continue
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if any(j!=index and d['bbox'][0]<=cx<=d['bbox'][2]
                   and d['bbox'][1]<=cy<=d['bbox'][3] for j,d in enumerate(items)):continue
            choices.append((ti,text))
        if len(choices)==1:plans.append((index,*choices[0]))
        elif choices:report['rejected'].append(dict(reference=ref,reason='ambiguous_model_spans'))
    claims=Counter(ti for _,ti,_ in plans)
    plans=[p for p in plans if claims[p[1]]==1]
    if len(plans)>max_switches:
        report['rejected'].append(dict(reason='model_budget_exceeded'));return result,report
    jobs=[];active=[]
    for index,ti,text in plans:
        a,b,c,d=text['bbox'];pad=max(2,math.ceil((d-b)/8))
        left,top=math.floor(a)-pad,math.floor(b)-pad
        right,bottom=math.ceil(c)+pad,math.ceil(d)+pad
        if not (0<=left<right<=rgb.shape[1] and 0<=top<bottom<=rgb.shape[0]):continue
        patch=rgb[top:bottom,left:right]
        jobs.extend(cv2.resize(patch,None,fx=3,fy=3,interpolation=m)
                    for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST))
        active.append((index,text))
    try:
        reads=recognize(jobs) if jobs else []
        report['views']=len(jobs)
        if len(reads)!=len(jobs):raise ValueError('Model view count mismatch')
        for i,(index,text) in enumerate(active):
            pair=reads[2*i:2*i+2];token=text['text'].strip()
            if not all(_confident(r.get('score')) and r.get('text','').strip()==token for r in pair):
                report['rejected'].append(dict(reference=items[index]['designator'],reason='view_disagreement'));continue
            result[index]['name']=token
            report['accepted'].append(dict(reference=items[index]['designator'],literal=token,
                bbox=text['bbox'],readings=pair))
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as error:
        return copy.deepcopy(items),dict(accepted=[],rejected=[dict(reason=type(error).__name__)],views=len(jobs))
    return result,report
