"""Joint reference/descriptor ownership for independently proposed symbols.

Only records literal, twice-observed words. It does not set output attributes,
create pins, merge networks or infer hidden part numbers.
"""
import math
import re
import hashlib

import numpy as np

from .segment import classify_designator,is_resistance_value
from .passive_values import is_capacitance_value


REFERENCE=re.compile(r'[A-Za-z]{1,8}[0-9]{1,5}[A-Za-z]?')


def measure_caption_word(rgb,word):
    """Observe coloured/achromatic text pixels without consuming red symbols."""
    if not word.get('complete'):return None
    a,b,c,d=word['bbox'];height,width=rgb.shape[:2]
    left,top=max(0,math.floor(a)-3),max(0,math.floor(b)-3)
    right,bottom=min(width,math.ceil(c)+3),min(height,math.ceil(d)+3)
    if not left<right or not top<bottom:return None
    crop=rgb[top:bottom,left:right];p=crop.astype(np.int16);dark=p.max(2)<225
    masks=[dark&(p[:,:,1]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,0]+20),
           dark&(p[:,:,0]>p[:,:,1]+20)&(p[:,:,2]>p[:,:,1]+20),
           dark&(p[:,:,2]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,1]+20),
           (p.max(2)<130)&(p.max(2)-p.min(2)<=25)]
    counts=[int(m.sum()) for m in masks];total=sum(counts)
    if total<3 or max(counts)<.7*total:return None
    family=int(np.argmax(counts));mask=masks[family];yy,xx=np.nonzero(mask)
    if xx.min()==0 or yy.min()==0 or xx.max()==mask.shape[1]-1 or yy.max()==mask.shape[0]-1:return None
    bounds=[int(left+xx.min()),int(top+yy.min()),int(left+xx.max()+1),int(top+yy.max()+1)]
    viewport=word.get('viewport_bbox')
    if viewport is not None and not (viewport[0]<bounds[0]<bounds[2]<viewport[2] and viewport[1]<bounds[1]<bounds[3]<viewport[3]):return None
    return dict(word,recognition_bbox=list(word['bbox']),bbox=bounds,
                measured_word_extent=dict(source_crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                    ink_family=('teal','magenta','blue','achromatic')[family],
                    text_pixels_only=True,reference_repair_authorized=False))


def _distance(a,b):
    return math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)


def _words(views):
    pools=[]
    for view in views:
        selected=[]
        for word in view:
            if (not word.get('complete') or not isinstance(word.get('text'),str)
                or type(word.get('score')) not in (int,float) or not .9<=word['score']<=1):continue
            if any(p['text']==word['text'] and _distance(p['bbox'],word['bbox'])<=3 for p in selected):continue
            selected.append(word)
        pools.append(selected)
    result=[]
    for word in pools[0]:
        choices=[p for p in pools[1] if p['text']==word['text'] and _distance(p['bbox'],word['bbox'])<=3]
        if len(choices)==1:result.append(dict(word,second_reading=choices[0]))
    return result


def _pair(reference,descriptor):
    a,b,c,d=reference['bbox'];x,y,z,w=descriptor['bbox'];font=max(d-b,w-y)
    if font<=0 or min(abs(a-x),abs(c-z))>font:return False
    if abs((b+d-y-w)/2)>2.5*font:return False
    overlap=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
    return overlap<.1*min((c-a)*(d-b),(z-x)*(w-y))


def owner_score(body,reference,descriptor):
    a,b,c,d=body.get('caption_bbox',body['bbox']);r=reference['bbox'];s=descriptor['bbox'];font=max(r[3]-r[1],s[3]-s[1])
    x1,y1,x2,y2=min(r[0],s[0]),min(r[1],s[1]),max(r[2],s[2]),max(r[3],s[3])
    options=[]
    if x1>=c-1:options.append((max(0,x1-c),abs((y1+y2-b-d)/2),d-b))
    if x2<=a+1:options.append((max(0,a-x2),abs((y1+y2-b-d)/2),d-b))
    if y1>=d-1:options.append((max(0,y1-d),abs((x1+x2-a-c)/2),c-a))
    if y2<=b+1:options.append((max(0,b-y2),abs((x1+x2-a-c)/2),c-a))
    values=[gap/font+across/max(font,span) for gap,across,span in options
            if gap<=3*font and across<=1.5*max(font,span)]
    return min(values) if values else None


def bind_symbol_captions(bodies,views,*,max_pairs=256,known_models=()):
    if len(views)!=2:raise ValueError('Two caption views required')
    if type(max_pairs) is not int or not 1<=max_pairs<=1024:raise ValueError('Bounded caption pair budget required')
    if not isinstance(known_models,(list,tuple,set)) or any(not isinstance(m,str) for m in known_models):
        raise ValueError('Explicit model lexicon required')
    known_models={m.upper() for m in known_models}
    words=_words(views);refs=[w for w in words if REFERENCE.fullmatch(w['text'])]
    descriptions=[w for w in words if (not REFERENCE.fullmatch(w['text']) or w['text'].upper() in known_models) and
                  2<=len(w['text'])<=64 and any(c.isalpha() for c in w['text'])]
    report=dict(accepted=[],reference_only=[],ambiguous=[],rejected=[],deferred=[],words=len(words));owned={}
    for ref in refs:
        for desc in descriptions:
            if not _pair(ref,desc):continue
            scores=[]
            for i,body in enumerate(bodies):
                kind=classify_designator(ref['text'])
                if body.get('type')=='led' and kind not in (None,'d','led'):continue
                if body.get('type')=='led' and (is_resistance_value(desc['text']) or is_capacitance_value(desc['text'])
                        or re.fullmatch(r'[0-9]+(?:\.[0-9]+)?\s*[nuµμm]?H',desc['text'],re.I)):
                    report['rejected'].append(dict(reference=ref['text'],descriptor=desc['text'],reason='incompatible_descriptor_dimension'));continue
                score=owner_score(body,ref,desc)
                if score is not None:scores.append((score,i))
            scores.sort()
            if not scores:continue
            if len(scores)>1 and scores[1][0]-scores[0][0]<=.5:
                report['ambiguous'].append(dict(reference=ref['text'],reason='body_ownership'));continue
            score,index=scores[0]
            owned.setdefault(index,[]).append(dict(reference=ref['text'],descriptor=desc['text'],
                reference_word=ref,descriptor_word=desc,score=score,body_index=index))
    for index,options in owned.items():
        options.sort(key=lambda p:p['score'])
        if len(options)>1 and options[1]['score']-options[0]['score']<=.5:
            report['ambiguous'].append(dict(body_index=index,reason='caption_ownership'));continue
        if len(report['accepted'])>=max_pairs:report['deferred'].append(dict(body_index=index));continue
        report['accepted'].append(options[0])
    claims={p['reference']:sum(q['reference']==p['reference'] for q in report['accepted']) for p in report['accepted']}
    accepted=[]
    for p in report['accepted']:
        if claims[p['reference']]!=1:report['ambiguous'].append(dict(reference=p['reference'],reason='repeated_reference'))
        else:accepted.append(p)
    report['accepted']=accepted
    occupied={p['body_index'] for p in accepted};used={p['reference'] for p in accepted};fallback={}
    for ref in refs:
        if ref['text'] in used or min(ref['score'],ref['second_reading']['score'])<.99:continue
        # This fallback is scoped to independently measured reference-colour
        # text. Blue net words and magenta parameters cannot supply identities.
        if ref.get('measured_word_extent',{}).get('ink_family') not in ('teal','achromatic'):continue
        options=[]
        for i,body in enumerate(bodies):
            if body.get('type')=='led' and classify_designator(ref['text']) not in (None,'d','led'):continue
            score=owner_score(body,ref,ref)
            if score is not None:options.append((score,i))
        options.sort()
        if not options or options[0][1] in occupied or len(options)>1 and options[1][0]-options[0][0]<=.5:continue
        score,index=options[0];fallback.setdefault(index,[]).append(dict(body_index=index,reference=ref['text'],
            descriptor=None,reference_word=ref,score=score,evidence='two_view_measured_reference_without_descriptor'))
    for index,options in fallback.items():
        options.sort(key=lambda p:p['score'])
        if len(options)>1 and options[1]['score']-options[0]['score']<=.5:
            report['ambiguous'].append(dict(body_index=index,reason='reference_only_ownership'));continue
        report['reference_only'].append(options[0])
    claims={p['reference']:sum(q['reference']==p['reference'] for q in report['reference_only']) for p in report['reference_only']}
    report['reference_only']=[p for p in report['reference_only'] if claims[p['reference']]==1]
    return report
