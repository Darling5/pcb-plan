"""Geometry-only proposals for small closed frames with one visible lead.

No reference prefix, component class, pin number, or library is inferred here.
"""
import copy
import cv2
import math
import numpy as np

from .power import _red_mask
from .visible_ic_pins import _horizontal_leads
from .lead_owned_words import word_views,agreed_word
from .small_reference_words import REFERENCE,confirmed_reference_score
from .visible_ic_pins import NUMBER


def find_single_terminal_frames(rgb, *, max_frames=256):
    if type(max_frames) is not int or not 1 <= max_frames <= 256:
        raise ValueError('Bounded frame budget required')
    if rgb.shape[0]*rgb.shape[1]>16_000_000:
        return [],dict(reason='pixel_budget')
    red=_red_mask(rgb).astype(np.uint8)
    contours,_=cv2.findContours(red,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if not (8<=w<=64 and 8<=h<=64 and .5<=w/h<=2):continue
        # A lead may extend inside the frame and notch its hole contour.
        # Verify the actual four borders instead of requiring a convex hole.
        if cv2.contourArea(contour)<.75*w*h:continue
        if x<2 or y<2 or x+w>=rgb.shape[1]-1 or y+h>=rgb.shape[0]-1:continue
        patch=red[y:y+h,x:x+w]
        if patch[2:-2,2:-2].mean()>.25:continue
        # Reject rotated diamonds and incomplete outlines.
        if min(patch[:2].max(axis=0).mean(),patch[-2:].max(axis=0).mean(),
               patch[:,:2].max(axis=1).mean(),patch[:,-2:].max(axis=1).mean())<.85:continue
        boxes.append([x,y,x+w-1,y+h-1])
    frames=[]
    for box in sorted(boxes,key=lambda b:-(b[2]-b[0])*(b[3]-b[1])):
        x,y,z,w=box
        if any(max(0,min(z,q[2])-max(x,q[0]))*max(0,min(w,q[3])-max(y,q[1]))
               /max(1,(z-x)*(w-y))>.5 for q in [p['bbox'] for p in frames]):continue
        reach=max(32,3*max(z-x,w-y))
        points=[]
        for transpose in (False,True):
            mask,bounds=(red.T,[y,x,w,z]) if transpose else (red,box)
            for side in ('left','right'):
                for a,b in _horizontal_leads(mask,bounds,side,reach=reach,require_complete=True):
                    centre=(bounds[1]+bounds[3])/2
                    if abs(b-centre)>max(2,.15*(bounds[3]-bounds[1])):continue
                    points.append([b,a] if transpose else [a,b])
        if len(points)!=1:continue
        frames.append(dict(bbox=box,point=points[0],evidence='closed_frame_one_complete_lead'))
        if len(frames)>max_frames:return [],dict(reason='frame_budget')
    return frames,dict(reason='ok',frames=len(frames),geometry_only=True)


def review_single_terminal_frames(rgb,texts,recognize,*,known_references=(),max_reviews=64):
    """Read the numeral at uniquely labelled frames; no class assignment yet."""
    if type(max_reviews) is not int or not 1<=max_reviews<=64:
        raise ValueError('Bounded terminal review budget required')
    frames,geometry=find_single_terminal_frames(rgb)
    report=dict(geometry=geometry,rejected=[],views=0,agreement_is_not_independent=True)
    known=set(known_references);rows=[]
    for frame in frames:
        x,y,z,w=frame['bbox'];cx,cy=(x+z)/2,(y+w)/2;px,py=frame['point']
        horizontal=abs(px-cx)>abs(py-cy);owners=[]
        for text in texts:
            literal=text.get('text','').strip();bounds=text.get('bbox')
            score=text.get('score',0)
            if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1:continue
            score=max(score,confirmed_reference_score(text) or 0)
            if (literal in known or not REFERENCE.fullmatch(literal) or score<.95
                    or not isinstance(bounds,(tuple,list)) or len(bounds)!=4
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds)):continue
            a,b,c,d=bounds;tx,ty=(a+c)/2,(b+d)/2
            if c<=a or d<=b:continue
            aligned=(abs(ty-cy)<=.5*(w-y) if horizontal else abs(tx-cx)<=.5*(z-x))
            external=(c<=x+2 or a>=z-2) if horizontal else (d<=y+2 or b>=w-2)
            gap=max(a-z,x-c,0) if horizontal else max(b-w,y-d,0)
            if aligned and external and gap<=1.5*max(z-x,w-y):owners.append(text)
        if len(owners)!=1:
            report['rejected'].append(dict(bbox=frame['bbox'],reason='nonunique_reference',count=len(owners)));continue
        image=rgb
        if not horizontal:
            width=rgb.shape[1];image=np.ascontiguousarray(np.rot90(rgb))
            x,y,z,w=y,width-z,w,width-x;px,py=py,width-px
        bounds=[math.floor(px)-3 if px<x else math.ceil(z)+2,
                math.floor(py-max(8,.85*(w-y))),
                math.floor(x)-2 if px<x else math.ceil(px)+4,math.floor(py)]
        views=word_views(image,bounds)
        if views is None:
            report['rejected'].append(dict(bbox=frame['bbox'],reason='missing_or_clipped_number'));continue
        rows.append(dict(frame=frame,reference=owners[0]['text'].strip(),anchor=owners[0],number_views=views))
    counts={r['reference']:sum(q['reference']==r['reference'] for q in rows) for r in rows}
    rows=[r for r in rows if counts[r['reference']]==1]
    if len(rows)>max_reviews:
        report['reason']='review_budget';return [],report
    if not callable(recognize):return [],dict(report,reason='no_reader')
    jobs=[view for row in rows for view in row['number_views']['views']]
    if not jobs:return [],dict(report,reason='no_owned_number_crops')
    words=recognize(jobs)
    if not isinstance(words,list) or len(words)!=len(jobs):raise ValueError('Terminal number recognition length mismatch')
    report['views']=len(jobs);accepted=[]
    for index,row in enumerate(rows):
        pair=words[2*index:2*index+2]
        if agreed_word(pair,NUMBER)!='1':
            report['rejected'].append(dict(reference=row['reference'],reason='number_not_confirmed_one',readings=pair));continue
        accepted.append(dict(reference=row['reference'],bbox=row['frame']['bbox'],
                             point=row['frame']['point'],number='1',number_readings=pair,
                             text_anchor=row['anchor'],number_bounds=row['number_views']['glyph_bounds']))
    return accepted,dict(report,reason='ok',accepted=len(accepted),component_type_assigned=False)


def recover_single_terminal_components(detections,rgb,texts,recognize):
    """Create a single-pin component only from the measured one-terminal proof."""
    result=copy.deepcopy(detections)
    try:
        proposals,report=review_single_terminal_frames(rgb,texts,recognize,
            known_references=[d.get('designator') for d in detections])
    except Exception as exc:
        return result,dict(reason='review_failed',error_type=type(exc).__name__,added=[])
    report['added']=[];report['overlap_rejected']=[]
    for p in proposals:
        a,b,c,d=p['bbox'];area=max(1,(c-a)*(d-b))
        overlaps=False
        for existing in result:
            x,y,z,w=existing['bbox']
            intersection=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
            if intersection/min(area,max(1,(z-x)*(w-y)))>.25:overlaps=True;break
        if overlaps:
            report['overlap_rejected'].append(p['reference']);continue
        result.append(dict(designator=p['reference'],type='pin',name=p['reference'],value=None,
            bbox=list(p['bbox']),centre=[(a+c)/2,(b+d)/2],orientation='box',text_anchor=p['text_anchor'],
            pins=[dict(number='1',name='1',point=list(p['point']))],
            score=min(r['score'] for r in p['number_readings']),single_terminal_evidence=copy.deepcopy(p)))
        report['added'].append(p['reference'])
    return result,report


def single_terminal_body_regions(detections):
    """Measured single-terminal frames must not become wire junctions."""
    regions=[]
    for item in detections:
        evidence=item.get('single_terminal_evidence') or {};pins=item.get('pins',[])
        if (item.get('type')!='pin' or evidence.get('reference')!=item.get('designator')
                or evidence.get('bbox')!=item.get('bbox') or len(pins)!=1
                or str(pins[0].get('number'))!='1' or pins[0].get('point')!=evidence.get('point')
                or agreed_word(evidence.get('number_readings',[]),NUMBER)!='1'):continue
        a,b,c,d=evidence['bbox']
        # Include the observed border pixels; ordinary small boxes are skipped
        # by stroke_mask's size rule and cannot provide this ownership proof.
        regions.append([a-1,b-1,c+2,d+2])
    return regions


def measured_frame_border_region(red, box):
    """Enclose all four observed border strokes, including a hole contour's rim.

    RETR_LIST can return the inside edge of an outlined symbol. A fixed pad
    around that edge can leave a continuous outer rail joining every pin.
    Measure repeated red support normal to each side instead; short outward
    leads cannot supply the required support along the full side.
    """
    a,b,c,d=box; height,width=red.shape
    if min(c-a,d-b)<8:return None
    bounds=[]
    for horizontal,face,start,end,extent in (
            (False,a,b+2,d-1,width),(False,c,b+2,d-1,width),
            (True,b,a+2,c-1,height),(True,d,a+2,c-1,height)):
        if end-start<4:return None
        positions=[]
        for cross in range(max(0,face-12),min(extent,face+13)):
            samples=red[cross,start:end] if horizontal else red[start:end,cross]
            if float(samples.mean())>=.85:positions.append(cross)
        groups=[]
        for position in positions:
            if groups and position==groups[-1][-1]+1:groups[-1].append(position)
            else:groups.append([position])
        nearby=[group for group in groups if min(abs(x-face) for x in group)<=1]
        if len(nearby)!=1 or len(nearby[0])>12:return None
        group=nearby[0]
        # A band hitting the search boundary may be clipped, so abstain.
        if group[0]<=max(0,face-12) or group[-1]>=min(extent-1,face+12):return None
        bounds.append((group[0],group[-1]))
    return [min(a,bounds[0][0]),min(b,bounds[2][0]),
            max(c,bounds[1][1])+1,max(d,bounds[3][1])+1]


def measured_multiterminal_body_regions(rgb, *, max_frames=32):
    """Unlabelled closed multi-lead bodies are barriers, never invented devices."""
    if type(max_frames) is not int or not 1<=max_frames<=32:
        raise ValueError('Bounded multi-terminal frame inventory required')
    height,width=rgb.shape[:2]
    if height*width>16_000_000:return [],dict(reason='pixel_budget')
    red=_red_mask(rgb).astype(np.uint8);candidates=[]
    for contour in cv2.findContours(red,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<12 or w*h>.4*width*height or cv2.contourArea(contour)<.75*w*h:continue
        if x<2 or y<2 or x+w>=width-1 or y+h>=height-1:continue
        patch=red[y:y+h,x:x+w]
        if patch[2:-2,2:-2].mean()>.2:continue
        if min(patch[:2].max(axis=0).mean(),patch[-2:].max(axis=0).mean(),
               patch[:,:2].max(axis=1).mean(),patch[:,-2:].max(axis=1).mean())<.85:continue
        box=[x,y,x+w-1,y+h-1];slots=[];banks=[]
        for transpose in (False,True):
            mask,bounds=(red.T,[y,x,y+h-1,x+w-1]) if transpose else (red,box)
            for side in ('left','right'):
                bank=_horizontal_leads(mask,bounds,side,require_complete=True);banks.append(len(bank))
                for a,b in bank:
                    slots.append([b,a] if transpose else [a,b])
        if max(banks,default=0)<3:continue
        region=measured_frame_border_region(red,box)
        if region is None:continue
        candidates.append(dict(bbox=box,points=slots,barrier_region=region))
    frames=[]
    for candidate in sorted(candidates,key=lambda p:-(p['bbox'][2]-p['bbox'][0])*(p['bbox'][3]-p['bbox'][1])):
        a,b,c,d=candidate['bbox'];area=max(1,(c-a)*(d-b))
        if any(max(0,min(c,q['bbox'][2])-max(a,q['bbox'][0]))*
               max(0,min(d,q['bbox'][3])-max(b,q['bbox'][1]))/area>.5 for q in frames):continue
        frames.append(candidate)
        if len(frames)>max_frames:return [],dict(reason='frame_budget')
    return [f['barrier_region'] for f in frames],dict(
        reason='ok',frames=frames,component_creation_authorized=False)


def measured_single_terminal_body_regions(rgb):
    """Geometry barriers need no OCR identity; they do not create terminals."""
    frames,report=find_single_terminal_frames(rgb)
    return [[a-1,b-1,c+2,d+2] for a,b,c,d in (f['bbox'] for f in frames)],dict(
        report,component_creation_authorized=False)
