"""Review contradictory OCR readings of one printed reference before body binding.

Only removes competing records of the same measured text span after two local
reads agree on an existing candidate. Never infers a reference from a sequence,
net, library, native schematic or evaluation answer.
"""
import math
import cv2
import numpy as np
from .segment import classify_designator, split_designator, EMITTABLE_TYPES


def _overlap(a,b):
    area=lambda p:(p[2]-p[0])*(p[3]-p[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/(area(a)+area(b)-intersection)


def _conductor_free_patch(rgb,bounds,boxes,labels,stats):
    a,b,c,d=bounds
    shared=[math.ceil(max(v[0] for v in boxes)),math.ceil(max(v[1] for v in boxes)),
            math.floor(min(v[2] for v in boxes)),math.floor(min(v[3] for v in boxes))]
    x1,y1,x2,y2=shared
    if x1>=x2 or y1>=y2:return None
    local=labels[b:d,a:c];remove=np.zeros(local.shape,bool)
    for label in set(np.unique(local))-{0}:
        x,y,w,h,_=stats[label]
        # The stroke must continue at least a glyph-height outside the union;
        # ordinary coloured suffix glyphs remain untouched.
        if max(a-x,b-y,x+w-c,y+h-d)<min(x2-x1,y2-y1):continue
        observed=local==label
        total=int(observed.sum())
        inside=int((labels[y1:y2,x1:x2]==label).sum())
        if total>=3 and inside<=.5*total:remove|=observed
    if not remove.any():return None
    word=rgb[y1:y2,x1:x2]
    ink=word.min(axis=2)<200
    kept=ink&~remove[y1-b:y2-b,x1-a:x2-a]
    if int(ink.sum())<12 or kept.sum()<.75*ink.sum():return None
    patch=rgb[b:d,a:c].copy();patch[remove]=255
    return patch,dict(removed_pixels=int(remove.sum()),shared_bbox=shared,
                      retained_shared_ink_fraction=float(kept.sum()/ink.sum()))


def review_designator_spans(texts,rgb,read_views,*,max_conflicts=32,conductor_guard=False):
    if type(conductor_guard) is not bool:raise ValueError('Conductor guard must be boolean')
    if type(max_conflicts) is not int or not 1<=max_conflicts<=32:
        raise ValueError('Bounded conflict review required')
    report=dict(accepted=[],unresolved=[],views=0,prediction_mutation_authorized=False)
    eligible={}
    for i,t in enumerate(texts):
        raw=t.get('text','').strip().upper()
        # Use the detector's exact interpretation: e.g. a damaged C38 reading
        # "C3£8" otherwise silently becomes a competing C3 at body assignment.
        token,_=split_designator(raw)
        box=t.get('bbox');kind=classify_designator(token)
        if (kind not in EMITTABLE_TYPES or not isinstance(box,(list,tuple)) or len(box)!=4
                or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box)
                or not 0<=box[0]<box[2]<=rgb.shape[1] or not 0<=box[1]<box[3]<=rgb.shape[0]):
            continue
        eligible[i]=(token,kind,box)
    if len(eligible)>2048:
        report['unresolved'].append(dict(reason='span_inventory_budget'))
        return list(texts),report
    neighbors={i:set() for i in eligible}
    indices=list(eligible)
    for n,i in enumerate(indices):
        for j in indices[n+1:]:
            if eligible[i][1]==eligible[j][1] and _overlap(eligible[i][2],eligible[j][2])>=.65:
                neighbors[i].add(j);neighbors[j].add(i)
    seen=set();groups=[]
    for i in indices:
        if i in seen:continue
        todo=[i];group=set()
        while todo:
            j=todo.pop()
            if j in group:continue
            group.add(j);todo.extend(neighbors[j]-group)
        seen.update(group)
        if len({eligible[j][0] for j in group})<2:continue
        if any(not group-{j}<=neighbors[j] for j in group):
            report['unresolved'].append(dict(indices=sorted(group),reason='nonexclusive_span_chain'))
            continue
        groups.append(sorted(group))
    if len(groups)>max_conflicts or groups and not callable(read_views):
        report['unresolved'].append(dict(reason='review_budget_or_reader_unavailable'))
        return list(texts),report
    jobs=[];proposals=[]
    labels=stats=None
    if groups and conductor_guard:
        p=rgb.astype(np.int16)
        conductor=(((p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+25))|
                   ((p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25))).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(conductor,8)
    for group in groups:
        boxes=[eligible[i][2] for i in group]
        a,b=map(math.floor,(min(p[0] for p in boxes),min(p[1] for p in boxes)))
        c,d=map(math.ceil,(max(p[2] for p in boxes),max(p[3] for p in boxes)))
        if c-a>256 or d-b>128:
            report['unresolved'].append(dict(indices=group,reason='span_size_budget'));continue
        patch=cv2.copyMakeBorder(rgb[b:d,a:c],4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
        raw_offset=len(jobs)
        for method in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch,None,fx=3,fy=3,interpolation=method))
        masked=_conductor_free_patch(rgb,[a,b,c,d],boxes,labels,stats) if conductor_guard else None
        masked_offset=None;mask_evidence=None
        if masked is not None:
            clean,mask_evidence=masked;masked_offset=len(jobs)
            clean=cv2.copyMakeBorder(clean,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
            for method in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):
                jobs.append(cv2.resize(clean,None,fx=3,fy=3,interpolation=method))
        proposals.append((group,[a,b,c,d],raw_offset,masked_offset,mask_evidence))
    if not jobs:return list(texts),report
    try:
        readings=read_views(jobs)
        if len(readings)!=len(jobs):raise ValueError('Local read count mismatch')
        report['views']=len(jobs);removed=set()
        for group,bounds,raw_offset,masked_offset,mask_evidence in proposals:
            offset=masked_offset if masked_offset is not None else raw_offset
            views=readings[offset:offset+2];choices={eligible[i][0] for i in group}
            names=[v.get('text','').strip().upper() for v in views]
            valid=all(isinstance(v.get('score'),(int,float)) and not isinstance(v['score'],bool)
                      and math.isfinite(v['score']) and .9<=v['score']<=1 for v in views)
            if not valid or names[0]!=names[1] or names[0] not in choices:
                report['unresolved'].append(dict(indices=group,reason='no_local_candidate_consensus'));continue
            matches=[i for i in group if eligible[i][0]==names[0]]
            def confidence(i):
                s=texts[i].get('score',0)
                return s if isinstance(s,(int,float)) and not isinstance(s,bool) and math.isfinite(s) else 0
            chosen=max(matches,key=lambda i:(confidence(i),-i))
            removed.update(set(group)-{chosen})
            report['accepted'].append(dict(indices=group,kept_index=chosen,reference=names[0],
                removed_indices=sorted(set(group)-{chosen}),bbox=bounds,readings=views,
                raw_readings=readings[raw_offset:raw_offset+2],conductor_mask=mask_evidence))
        return [t for i,t in enumerate(texts) if i not in removed],report
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as error:
        report['accepted']=[]
        report['unresolved'].append(dict(reason='local_review_failed',error_type=type(error).__name__))
        return list(texts),report
