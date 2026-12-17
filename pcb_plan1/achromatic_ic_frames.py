"""Recover reference-owned red frames with observed achromatic pin leads.

Only actual dark ink can bridge an interrupted border. Pin identifiers and
names are literal OCR fields; missing or conflicting fields stay unresolved.
"""
import copy
import re
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .segment import find_rectangles,_rectangle_red_coverage,split_designator
from .visible_ic_pins import _horizontal_leads
from .wire import _runs


REFERENCE=re.compile(r'(?:U|IC)[0-9]+[A-Z]?')
PIN_ID=re.compile(r'(?:[0-9]+[A-Za-z]?|[A-Za-z]{1,2}[0-9]+|PAD|EP|EPAD)')


def bind_frame_fields(box,slots,texts):
    a,b,c,d=box;mid=(a+c)/2;pins=[];unresolved=[]
    for side,points in slots.items():
        for x,y in points:
            numbers=[];names=[]
            for t in texts:
                if type(t.get('score')) not in (int,float) or not .9<=t['score']<=1:continue
                x1,y1,x2,y2=t['bbox'];height=y2-y1;tx=(x1+x2)/2;word=t['text'].strip()
                if height<=0:continue
                outside=(x<=tx<=a if side=='left' else c<=tx<=x)
                if PIN_ID.fullmatch(word) and outside and abs(y2-y)<=height/2:
                    numbers.append((abs(y2-y),word))
                inside=a<=x1<x2<=c and (tx<mid if side=='left' else tx>mid)
                if inside and re.search('[A-Za-z]',word) and abs((y1+y2)/2-y)<=height/2:
                    names.append((abs((y1+y2)/2-y),word))
            # Repeated identical observations are evidence, not competing names.
            numbers=sorted(set(numbers));names=sorted(set(names))
            unique=lambda v:bool(v) and (len(v)==1 or v[1][0]-v[0][0]>2)
            if unique(numbers) and unique(names):
                pins.append(dict(number=numbers[0][1],name=names[0][1],point=[x,y]))
            else:unresolved.append(dict(side=side,point=[x,y]))
    counts=Counter(p['number'] for p in pins)
    for p in pins:
        if counts[p['number']]>1:unresolved.append(dict(point=p['point'],reason='duplicate_pin_identifier'))
    return [p for p in pins if counts[p['number']]==1],unresolved


def observe_achromatic_ics(rgb,texts):
    report=dict(models=[],rejected=[],network_mutation_authorized=False)
    if len(texts)>4096:return report
    pixels=np.asarray(rgb).astype(np.int16);red=_red_mask(rgb)
    dark=pixels.max(axis=2)<180
    achromatic=dark & (pixels.max(axis=2)-pixels.min(axis=2)<=25)
    frame_mask=red.copy()
    for shape in ((7,1),(1,7)):
        closed=cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_CLOSE,np.ones(shape,np.uint8))>0
        frame_mask|=closed & dark
    segments=[]
    for horizontal in (True,False):
        runs=_runs(frame_mask.astype(np.uint8),horizontal,20,5)
        if len(runs)>512:return report
        for r in runs:
            segments.append([[r['a'],r['fixed']],[r['b'],r['fixed']]] if horizontal
                            else [[r['fixed'],r['a']],[r['fixed'],r['b']]])
    boxes=find_rectangles(segments,min_side=24)
    if len(boxes)>32:return report
    for box in boxes:
        a,b,c,d=box
        if _rectangle_red_coverage(red,box)<.85:continue
        refs=[]
        for t in texts:
            ref,tail=split_designator(t['text']);x1,y1,x2,y2=t['bbox'];height=y2-y1
            if (REFERENCE.fullmatch(ref or '') and t.get('score',0)>=.9 and height>0
                    and (y1+y2)/2<b and abs(y2-b)<=height and a-height<=(x1+x2)/2<=c):
                refs.append((ref,t,tail))
        if len(refs)!=1:continue
        slots={side:_horizontal_leads(achromatic,box,side,require_complete=True) for side in ('left','right')}
        if sum(map(len,slots.values()))<3:continue
        pins,unresolved=bind_frame_fields(box,slots,texts)
        if len(pins)<3:continue
        ref,anchor,tail=refs[0];model_words=[]
        for t in texts:
            word=t['text'].strip();x1,y1,x2,y2=t['bbox'];height=y2-y1
            if (t.get('score',0)>=.9 and height>0 and re.fullmatch(r'[A-Za-z][A-Za-z0-9_.+/-]*',word)
                    and re.search('[0-9]',word) and not re.fullmatch(r'(?:U|IC|R|C|D|L|J|Q|TP)[0-9]+[A-Z]?',word)
                    and (y1+y2)/2>d and abs(y1-d)<=1.5*height and a-height<=(x1+x2)/2<=c+height):
                model_words.append(word)
        if tail and re.match(r'[A-Za-z].*[0-9]',tail):model_words.append(tail)
        words=set(model_words)
        report['models'].append(dict(reference=ref,anchor=copy.deepcopy(anchor),bbox=list(box),
            pins=pins,unresolved=unresolved,slots=copy.deepcopy(slots),lead_count=sum(map(len,slots.values())),
            model_name=next(iter(words)) if len(words)==1 else None))
    claims=Counter(m['reference'] for m in report['models'])
    report['models']=[m for m in report['models'] if claims[m['reference']]==1]
    return report


def recover_achromatic_ics(detections,texts,rgb):
    result=copy.deepcopy(detections);observations=observe_achromatic_ics(rgb,texts)
    report=dict(updated=[],removed_model_aliases=[],rejected=[]);remove=set()
    refs=Counter(d['designator'] for d in detections)
    for model in observations['models']:
        ref=model['reference']
        if refs[ref]>1:continue
        index=next((i for i,d in enumerate(detections) if d['designator']==ref),None)
        old=detections[index] if index is not None else dict(designator=ref,type='box',name=None,value=None,
            score=float(model['anchor']['score']))
        if old.get('type')!='box' or old.get('pins'):continue
        a,b,c,d=model['bbox'];aliases=[];conflict=False
        for j,other in enumerate(detections):
            if j==index:continue
            x1,y1,x2,y2=other.get('output_bbox') or other['bbox']
            inside=a<=x1<x2<=c and b<=y1<y2<=d
            if other['designator']==model['model_name']:
                if inside and not other.get('pins'):aliases.append(j)
                else:conflict=True
            elif inside and (other.get('pins') or other.get('type')=='box'):conflict=True
        if conflict:
            report['rejected'].append(dict(reference=ref,reason='existing_body_owner'));continue
        target=result[index] if index is not None else copy.deepcopy(old)
        target.update(bbox=[a,b,c,d],output_bbox=[a,b,c,d],wire_bbox=[a,b,c,d],
            centre=[(a+c)/2,(b+d)/2],orientation='box',pins=copy.deepcopy(model['pins']),
            text_anchor=copy.deepcopy(model['anchor']),reference_evidence='local_body_reference_ownership',
            pin_candidate_origin='literal_achromatic_lead_fields',achromatic_ic_evidence=copy.deepcopy(model))
        for key in ('anonymous_model_evidence','geometry_box_override'):target.pop(key,None)
        if model['model_name'] is not None:target['name']=model['model_name']
        if index is None:result.append(target)
        remove.update(aliases)
        report['updated'].append(dict(reference=ref,bbox=model['bbox'],pins=len(model['pins']),
            lead_count=model['lead_count'],unresolved=model['unresolved'],model_name=model['model_name']))
    report['removed_model_aliases']=[detections[i]['designator'] for i in sorted(remove)]
    return [d for i,d in enumerate(result) if i not in remove],report


def review_owned_achromatic_fields(detections,rgb,read_labels,max_boxes=8,recognize=None,
                                  vendor_tables=(),adjudicate=None):
    """Fill unresolved physical slots only when two local OCR views agree."""
    result=copy.deepcopy(detections);report=dict(added=[],conflicts=[],unresolved=[],views=0)
    if not callable(read_labels):return result,report
    if type(max_boxes) is not int or not 0<=max_boxes<=8:raise ValueError('Bounded IC field review required')
    scheduled=[i for i,d in enumerate(detections) if d.get('achromatic_ic_evidence',{}).get('unresolved')]
    if len(scheduled)>max_boxes:
        report['unresolved'].append(dict(reason='review_budget'));return result,report
    for index in scheduled:
        item=detections[index];evidence=item['achromatic_ic_evidence'];slots=evidence['slots']
        observations=[]
        try:
            for black in (False,True):
                texts=read_labels(rgb,item['bbox'],black)
                report['views']+=1
                pins,_=bind_frame_fields(item['bbox'],slots,texts)
                observations.append({tuple(p['point']):p for p in pins})
        except Exception as exc:
            report['unresolved'].append(dict(reference=item['designator'],reason='local_ocr_failed',error=type(exc).__name__))
            continue
        target=result[index];by_point={tuple(p['point']):p for p in target['pins']}
        numbers={p['number'] for p in target['pins']};filled=set()
        for point in sorted(observations[0].keys() & observations[1].keys()):
            left,right=observations[0][point],observations[1][point]
            if (left['number'],left['name'])!=(right['number'],right['name']):
                report['conflicts'].append(dict(reference=item['designator'],point=list(point),reason='views_disagree'));continue
            old=by_point.get(point)
            if old is not None:
                if (old['number'],old['name'])!=(left['number'],left['name']):
                    report['conflicts'].append(dict(reference=item['designator'],point=list(point),reason='existing_field_disagrees',
                        existing=copy.deepcopy(old),proposed=copy.deepcopy(left)))
                continue
            if left['number'] in numbers:
                report['conflicts'].append(dict(reference=item['designator'],point=list(point),reason='duplicate_identifier'));continue
            target['pins'].append(copy.deepcopy(left));numbers.add(left['number']);filled.add(point)
            report['added'].append(dict(reference=item['designator'],pin=copy.deepcopy(left)))
        if callable(recognize):
            from .lead_owned_words import recover_lead_owned_words
            try:
                candidate,word_review=recover_lead_owned_words(target,rgb,target['pins'],recognize,observed_slots=slots)
                report.setdefault('word_reviews',[]).append(dict(reference=item['designator'],detail=word_review))
                occupied={tuple(p['point']) for p in target['pins']}
                for pin in candidate:
                    if tuple(pin['point']) in occupied or pin['number'] in numbers:continue
                    target['pins'].append(copy.deepcopy(pin));occupied.add(tuple(pin['point']));numbers.add(pin['number'])
                    filled.add(tuple(pin['point']));report['added'].append(dict(reference=item['designator'],pin=copy.deepcopy(pin),source='owned_word_views'))
            except Exception as exc:
                report['unresolved'].append(dict(reference=item['designator'],reason='owned_word_ocr_failed',error=type(exc).__name__))
        target['achromatic_ic_evidence']['unresolved']=[p for p in evidence['unresolved'] if tuple(p['point']) not in filled]
        report['unresolved'].extend(dict(reference=item['designator'],**p) for p in target['achromatic_ic_evidence']['unresolved'])
    if callable(adjudicate):
        from .vendor_pin_conflicts import review_vendor_word_conflicts
        result,vendor_review=review_vendor_word_conflicts(
            result,report.get('word_reviews',[]),vendor_tables,adjudicate)
        report['vendor_review']=vendor_review
        report['unresolved']=[dict(reference=d['designator'],**p) for d in result
            for p in d.get('achromatic_ic_evidence',{}).get('unresolved',[])]
    return result,report
