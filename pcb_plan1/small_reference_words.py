"""Bounded colour-glyph reference proposals, independent of CAD/GT data.

Proposals carry no component type, pin, or wire. Shared OCR views are not
independent observations and require downstream geometric ownership checks.
"""
import copy
import math
import re
from collections import Counter

import cv2
import numpy as np

REFERENCE = re.compile(r'[A-Za-z]{1,8}[0-9]{1,4}[A-Za-z]?')
NUMERIC_LITERAL = re.compile(r'[0-9]{1,7}(?:\.[0-9]{1,6})?')


def split_connected_text_rows(glyphs, labels):
    """Split a tall CC only when separate neighbouring rows prove the cut.

    The original label raster and every foreground pixel are preserved. This
    supplies OCR word geometry, never a character or component identity.
    """
    starts={};ends={}
    for g in glyphs:
        starts.setdefault(g['x']//32,[]).append(g)
        ends.setdefault((g['x']+g['w'])//32,[]).append(g)
    result=[];splits=0
    for g in glyphs:
        choices={}
        if g['h']>=14:
            for right,index in ((True,starts),(False,ends)):
                edge=g['x']+g['w'] if right else g['x']
                low,high=(edge-1,edge+30) if right else (edge-30,edge+1)
                neighbours=[]
                for bucket in range(low//32,high//32+1):
                    for peer in index.get(bucket,[]):
                        gap=peer['x']-edge if right else edge-peer['x']-peer['w']
                        if (peer['label']!=g['label'] and -1<=gap<=.8*peer['h']
                                and g['h']>=1.6*peer['h'] and g['w']<=1.5*peer['h']
                                and g['y']-3<=peer['y'] and peer['y']+peer['h']<=g['y']+g['h']+3):
                            neighbours.append(peer)
                rows=[]
                for peer in sorted(neighbours,key=lambda p:p['y']+p['h']):
                    matches=[row for row in rows if
                        abs(row[0]['y']+row[0]['h']-peer['y']-peer['h'])<=max(2,.25*peer['h'])
                        and .75<=row[0]['h']/peer['h']<=1.35]
                    if len(matches)==1:matches[0].append(peer)
                    else:rows.append([peer])
                if len(rows)!=2:continue
                upper,lower=rows
                up_end=max(p['y']+p['h'] for p in upper);down_start=min(p['y'] for p in lower)
                heights=[float(np.median([p['h'] for p in row])) for row in rows]
                if up_end>down_start+1 or max(heights)>1.35*min(heights):continue
                cut=math.ceil((up_end+down_start)/2)
                if not g['y']+6<=cut<=g['y']+g['h']-6:continue
                parts=[]
                for lo,hi,expected in ((g['y'],cut,heights[0]),(cut,g['y']+g['h'],heights[1])):
                    yy,xx=np.nonzero(labels[lo:hi,g['x']:g['x']+g['w']]==g['label'])
                    if not len(xx):break
                    h=int(yy.max()-yy.min()+1)
                    if len(xx)<3 or not .65*expected<=h<=1.35*expected:break
                    parts.append(dict(g,x=g['x']+int(xx.min()),y=lo+int(yy.min()),
                        w=int(xx.max()-xx.min()+1),h=h))
                if len(parts)==2:choices[cut]=parts
        if len(choices)==1:
            result.extend(next(iter(choices.values())));splits+=1
        else:result.append(g)
    return result,splits


def word_candidates(rgb, max_words=2048):
    if type(max_words) is not int or not 1 <= max_words <= 2048:
        raise ValueError('Bounded word budget required')
    if rgb.shape[0]*rgb.shape[1] > 16_000_000:
        return [], dict(reason='pixel_budget',candidates=0)
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV)
    boxes=[];row_splits=0
    for hue in range(6):
        mask=((hsv[:,:,0]//30==hue)&(hsv[:,:,1]>70)&(hsv[:,:,2]<245)).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        glyphs=[]
        for index,(x,y,w,h,area) in enumerate(stats[1:],1):
            if 6<=h<=36 and 1<=w<=4*h and area>=3:
                glyphs.append(dict(x=int(x),y=int(y),w=int(w),h=int(h),label=index))
        if len(glyphs)>10000:return [],dict(reason='glyph_budget',candidates=0)
        glyphs,count=split_connected_text_rows(glyphs,labels);row_splits+=count
        if len(glyphs)>10000:return [],dict(reason='glyph_budget',candidates=0)
        rows=[]
        for g in sorted(glyphs,key=lambda g:(g['y']+g['h'],g['x'])):
            bottom=g['y']+g['h']
            choices=[r for r in rows if abs(r['bottom']-bottom)<=max(2,.25*g['h'])
                     and .6<=r['height']/g['h']<=1.6]
            if choices:
                r=min(choices,key=lambda r:abs(r['bottom']-bottom));r['glyphs'].append(g)
            else:rows.append(dict(bottom=bottom,height=g['h'],glyphs=[g]))
        for row in rows:
            groups=[]
            for g in sorted(row['glyphs'],key=lambda g:g['x']):
                if groups and -1<=g['x']-groups[-1][-1]['x']-groups[-1][-1]['w']<=.8*max(g['h'],groups[-1][-1]['h']):
                    groups[-1].append(g)
                else:groups.append([g])
            for group in groups:
                x=min(g['x'] for g in group);y=min(g['y'] for g in group)
                right=max(g['x']+g['w'] for g in group);bottom=max(g['y']+g['h'] for g in group)
                h=bottom-y;w=right-x
                if not (2<=len(group)<=10 or len(group)==1 and w>=1.3*h):continue
                if not 1.1*h<=w<=10*h:continue
                ids=[g['label'] for g in group]
                keep=np.isin(labels[y:bottom,x:right],ids)
                color=np.full((h,w,3),255,np.uint8);color[keep]=rgb[y:bottom,x:right][keep]
                mono=np.full_like(color,255);mono[keep]=0
                scale=max(2,min(6,48/h))
                views=[cv2.resize(cv2.copyMakeBorder(v,4,4,4,4,cv2.BORDER_CONSTANT,
                    value=(255,255,255)),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) for v in (color,mono)]
                boxes.append(dict(bbox=[x,y,right,bottom],views=views,colour_band=hue))
                if len(boxes)>max_words:return [],dict(reason='word_budget',candidates=len(boxes))
    return boxes,dict(reason='ok',candidates=len(boxes),split_connected_rows=row_splits)


def oriented_word_candidates(rgb, max_words=2048, orientations=(0,), *, horizontal_texts=()):
    """Return source-coordinate boxes under one shared OCR word budget."""
    if (not isinstance(orientations,(tuple,list)) or not orientations
            or any(type(v) is not int or v not in (0,90,270) for v in orientations)
            or len(set(orientations))!=len(orientations)):
        raise ValueError('Unique supported reference orientations required')
    height,width=rgb.shape[:2];boxes=[];scans=[]
    rotation_rgb=rgb
    if any(angle for angle in orientations) and horizontal_texts:
        rotation_rgb=rgb.copy()
        for text in horizontal_texts:
            bounds=text.get('bbox')
            if (not isinstance(bounds,(tuple,list)) or len(bounds)!=4
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds)):
                continue
            x,y,z,w=bounds
            # Only measured horizontal text is suppressed in the OCR views;
            # geometry and the unrotated source image are never changed.
            if (0<w-y<=40 and z-x>1.5*(w-y)
                    and z>0 and w>0 and x<width and y<height):
                rotation_rgb[max(0,math.floor(y)):min(height,math.ceil(w)),
                             max(0,math.floor(x)):min(width,math.ceil(z))]=255
    for angle in orientations:
        rotated=rgb if angle==0 else np.ascontiguousarray(np.rot90(rotation_rgb,angle//90))
        candidates,scan=word_candidates(rotated,max_words)
        scans.append(dict(scan,orientation=angle))
        if scan['reason']!='ok':return [],dict(scan,scans=scans)
        for candidate in candidates:
            x,y,z,w=candidate['bbox']
            if angle==90:candidate['bbox']=[width-w,x,width-y,z]
            elif angle==270:candidate['bbox']=[y,height-z,w,height-x]
            candidate['orientation']=angle
        boxes.extend(candidates)
        if len(boxes)>max_words:return [],dict(reason='word_budget',candidates=len(boxes),scans=scans)
    return boxes,dict(reason='ok',candidates=len(boxes),scans=scans)


def propose_small_references(rgb, recognize, max_words=2048, *, orientations=(0,), horizontal_texts=()):
    boxes,report=oriented_word_candidates(rgb,max_words,orientations,horizontal_texts=horizontal_texts)
    report.update(accepted=[],numeric_literals=[],rejected=0,views=0,agreement_is_not_independent=True)
    if not callable(recognize) or not boxes:return [],report
    jobs=[v for b in boxes for v in b['views']];reads=[]
    try:
        for start in range(0,len(jobs),320):
            batch=recognize(jobs[start:start+320])
            report['views']+=len(jobs[start:start+320])
            if not isinstance(batch,list) or len(batch)!=len(jobs[start:start+320]):raise ValueError('OCR result length')
            reads.extend(batch)
    except Exception as exc:
        report.update(reason='ocr_failed',error_type=type(exc).__name__);return [],report
    proposals=[];seen=set()
    for i,box in enumerate(boxes):
        pair=reads[2*i:2*i+2];words=[r.get('text','').strip() for r in pair]
        scores=[r.get('score') for r in pair]
        if (words[0]==words[1] and NUMERIC_LITERAL.fullmatch(words[0]) and
                all(type(s) in (int,float) and math.isfinite(s) and .95<=s<=1 for s in scores)):
            report['numeric_literals'].append(dict(text=words[0],bbox=copy.deepcopy(box['bbox']),
                readings=copy.deepcopy(pair),colour_band=box['colour_band'],orientation=box['orientation']))
        if (words[0]!=words[1] or not REFERENCE.fullmatch(words[0])
                or any(type(s) not in (int,float) or not math.isfinite(s) or not .9<=s<=1 for s in scores)):
            report['rejected']+=1;continue
        proposal=dict(text=words[0],score=min(scores),bbox=box['bbox'],source='measured_colour_glyphs',
                      reference_word_readings=copy.deepcopy(pair),colour_band=box['colour_band'])
        key=(proposal['text'],tuple(proposal['bbox']))
        if key in seen:continue
        seen.add(key)
        if box['orientation']:proposal['reference_orientation']=box['orientation']
        proposals.append(proposal);report['accepted'].append(dict(proposal,readings=copy.deepcopy(pair)))
    if len(report['numeric_literals'])>512:
        report['numeric_literals']=[];report['numeric_literal_budget_exceeded']=True
    return proposals,report


def confirmed_reference_score(text):
    """Minimum measured view score, not a fused probability or new literal."""
    evidence=text.get('measured_reference_confirmation')
    if not isinstance(evidence,dict) or evidence.get('text')!=text.get('text'):return None
    pair=evidence.get('readings',[])
    if not isinstance(pair,list) or len(pair)!=2:return None
    if any(not isinstance(r,dict) or r.get('text')!=text['text'] or
           type(r.get('score')) not in (int,float) or not math.isfinite(r['score'])
           or not .9<=r['score']<=1 for r in pair):return None
    boxes=[text.get('bbox'),evidence.get('bbox')]
    if any(not isinstance(b,(list,tuple)) or len(b)!=4 or any(
            type(v) not in (int,float) or not math.isfinite(v) for v in b)
            or b[2]<=b[0] or b[3]<=b[1] for b in boxes):return None
    (a,b,c,d),(x,y,z,w)=boxes
    overlap=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
    if overlap/min((c-a)*(d-b),(z-x)*(w-y))<=.5:return None
    return min(r['score'] for r in pair)


def merge_reference_proposals(primary, proposals):
    """Retain all baseline text; ambiguous identity or spatial conflicts abstain."""
    result=copy.deepcopy(primary);report=dict(added=[],conflicts=[],confirmed=[])
    counts=Counter(p['text'].upper() for p in proposals)
    existing={p['text'].strip().upper() for p in primary}
    for p in proposals:
        word=p['text'].upper()
        if word in existing:
            matches=[old for old in result if old['text']==p['text']]
            if len(matches)==1 and counts[word]==1 and p.get('source')=='measured_colour_glyphs':
                candidate=dict(matches[0],measured_reference_confirmation=dict(
                    text=p['text'],bbox=copy.deepcopy(p['bbox']),readings=copy.deepcopy(p.get('reference_word_readings',[])),
                    colour_band=p.get('colour_band'),reference_orientation=p.get('reference_orientation',0)))
                if confirmed_reference_score(candidate) is not None:
                    matches[0]['measured_reference_confirmation']=candidate['measured_reference_confirmation']
                    report['confirmed'].append(dict(text=p['text'],bbox=copy.deepcopy(p['bbox'])))
            continue
        if counts[word]!=1:
            report['conflicts'].append(dict(text=p['text'],reason='duplicate_proposal_identity'));continue
        a,b,c,d=p['bbox'];area=max(1,(c-a)*(d-b))
        overlaps=False
        for old in result:
            x,y,z,w=old['bbox']
            intersection=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
            if intersection/min(area,max(1,(z-x)*(w-y)))>.25:
                overlaps=True;break
        if overlaps:
            report['conflicts'].append(dict(text=p['text'],reason='baseline_text_overlap'));continue
        result.append(copy.deepcopy(p));existing.add(word);report['added'].append(copy.deepcopy(p))
    return result,report


def merge_oriented_reference_proposals(primary, proposals):
    """An optional rotation cannot withdraw an accepted horizontal proposal.

    Conflicting new rotated identities still abstain. No OCR score or original
    bounding box is promoted when a different orientation proposes that identity.
    """
    horizontal=[p for p in proposals if not p.get('reference_orientation',0)]
    rotated=[p for p in proposals if p.get('reference_orientation',0)]
    base,first=merge_reference_proposals(primary,horizontal)
    result,second=merge_reference_proposals(base,rotated)
    return result,dict(horizontal=first,rotated=second)


def measured_reference_bounds(anchor, reference):
    if not isinstance(anchor,dict) or anchor.get('text')!=reference:return None
    if (confirmed_reference_score(anchor) or 0)>=.95:
        return anchor['measured_reference_confirmation']['bbox']
    readings=anchor.get('reference_word_readings')
    if (anchor.get('source')!='measured_colour_glyphs' or not isinstance(readings,list) or len(readings)!=2
            or any(not isinstance(r,dict) or r.get('text')!=reference or
                   type(r.get('score')) not in (int,float) or not math.isfinite(r['score'])
                   or not .95<=r['score']<=1 for r in readings)):return None
    return anchor.get('bbox')

