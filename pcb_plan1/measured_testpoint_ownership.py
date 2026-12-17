"""Resolve source-word/testpoint claims simultaneously, never first-come-first-win.

This optional stage uses
only image pixels and measured OCR word proposals; no reference answers,
part-number tables or generated identities are accepted.
"""
import copy
import hashlib
import math
import re
from collections import Counter

import cv2
import numpy as np
from .power import _red_mask

from .pin_geometry import observe_testpoint_symbols,testpoint_detection
from .unique_body_assignment import forced_owners
from .caption_row_geometry import complete_caption_neighbourhood

LABEL=re.compile(r'TP[0-9]+[A-Z]?')


def _box_valid(b,shape):
    return (isinstance(b,(list,tuple)) and len(b)==4
        and all(type(v) in (int,float) and math.isfinite(v) for v in b)
        and 0<=b[0]<b[2]<=shape[1] and 0<=b[1]<b[3]<=shape[0])


def observed_ring_bounds(rgb, candidate):
    """Separate a circular body from its stem using its hole and free rays.

    A long attached lead can affect one ray, but cannot enlarge the circular
    body supported by the remaining source pixels. No contact is moved.
    """
    b=candidate['bbox'];h,w=rgb.shape[:2]
    left=max(0,math.floor(b[0]));top=max(0,math.floor(b[1]))
    right=min(w,math.ceil(b[2]));bottom=min(h,math.ceil(b[3]))
    if left>=right or top>=bottom:return None
    mask=_red_mask(rgb[top:bottom,left:right]).astype(np.uint8)
    contours,hierarchy=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:return None
    rings=[]
    for i,contour in enumerate(contours):
        if hierarchy[0][i][3]<0:continue
        x,y,cw,ch=cv2.boundingRect(contour)
        if min(cw,ch)<3 or not .8<=cw/ch<=1.25:continue
        centre=[x+(cw-1)/2,y+(ch-1)/2];rays=[]
        for angle in np.arange(8)*np.pi/4:
            seen=False;last=None
            for distance in np.arange(0,3*max(cw,ch),.5):
                xx=round(centre[0]+distance*math.cos(angle));yy=round(centre[1]+distance*math.sin(angle))
                if not (0<=xx<mask.shape[1] and 0<=yy<mask.shape[0]):break
                if mask[yy,xx]:seen=True;last=float(distance)
                elif seen:break
            rays.append(last)
        finite=[r for r in rays if r is not None]
        if len(finite)!=8:continue
        radius=float(np.median(finite));tolerance=max(1.25,.12*radius)
        if sum(abs(r-radius)<=tolerance for r in finite)<6:continue
        if sum(abs(rays[j]-radius)<=tolerance for j in (0,2,4,6))<3:continue
        cx,cy=left+centre[0],top+centre[1]
        bounds=[cx-radius,cy-radius,cx+radius,cy+radius]
        if not _box_valid(bounds,rgb.shape):continue
        rings.append(dict(bbox=bounds,hole_bbox=[left+x,top+y,left+x+cw,top+y+ch],
                          ray_outer_radii=rays,source_observed=True,contact_changed=False))
    return rings[0] if len(rings)==1 else None


def recover_measured_testpoint_claims(rgb,observation,*,max_references=64):
    if type(max_references) is not int or not 1<=max_references<=128:
        raise ValueError('Bounded measured testpoint budget required')
    if observation.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():
        raise ValueError('Measured words belong to another image')
    report=dict(accepted=[],rejected=[],deferred=[],legacy_geometry_unchanged=True,
                source_only=True,agreement_is_not_independent=True,
                limitation='Only source-supported red ring/contact symbols are covered; geometry and source-label checks do not certify complete-pipeline scoring.')
    words=[];seen=set()
    for p in observation.get('proposals',[]):
        name=p.get('text');b=p.get('bbox')
        if not isinstance(name,str) or LABEL.fullmatch(name) is None or not _box_valid(b,rgb.shape):
            continue
        complete=complete_caption_neighbourhood(rgb,p)
        if complete is None:
            report['rejected'].append(dict(reference=name,reason='incomplete_source_word_extent',bbox=list(b)));continue
        p=dict(p,source_word_extent=complete['caption_neighbourhood_proof'])
        key=(name,tuple(b))
        if key not in seen:seen.add(key);words.append(p)
    # All source claims count, including a weak competing reading. Confidence
    # cannot authorize silently discarding a different occurrence of one ID.
    identities=Counter(p['text'] for p in words);plans=[]
    symbols=observe_testpoint_symbols(rgb)
    if len(symbols)>256:
        report['deferred'].append(dict(reason='symbol_budget'));return [],report
    bodies={}
    for i,symbol in enumerate(symbols):
        template=testpoint_detection(symbol,dict(text='UNASSIGNED',score=1,bbox=[0,0,1,1]))
        ring=observed_ring_bounds(rgb,template)
        if ring is not None:bodies[str(i)]=(symbol,ring)
    def supports(word,symbol,ring):
        r=word['bbox'];b=ring['bbox'];font=min(r[2]-r[0],r[3]-r[1])
        cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2;tx,ty=(r[0]+r[2])/2,(r[1]+r[3])/2
        gap=math.hypot(max(0,b[0]-r[2],r[0]-b[2]),max(0,b[1]-r[3],r[1]-b[3]))
        if gap>3*font:return False
        free_face=((r[2]<=b[0] or r[0]>=b[2]) and abs(ty-cy)<=.75*font or
                   (r[3]<=b[1] or r[1]>=b[3]) and abs(tx-cx)<=.75*font)
        if not free_face:return False
        # A caption belongs on a free face, not down the attached lead.
        dx,dy=symbol[4]-cx,symbol[5]-cy
        return (tx-cx)*dx+(ty-cy)*dy<=max(1,font)

    for p in words:
        cid=p['text'];reads=p.get('reference_word_readings');band=p.get('colour_band')
        if identities[cid]!=1:
            report['rejected'].append(dict(reference=cid,reason='repeated_source_identity',bbox=p['bbox']));continue
        if (p.get('source')!='measured_colour_glyphs' or type(band) is not int or not 0<=band<6
                or not isinstance(reads,list) or len(reads)!=2 or any(
                    not isinstance(r,dict) or r.get('text')!=cid
                    or type(r.get('score')) not in (int,float) or not math.isfinite(r['score'])
                    or not .99<=r['score']<=1 for r in reads)):
            report['rejected'].append(dict(reference=cid,reason='unconfirmed_measured_word'));continue
        if len(plans)>=max_references:
            report['deferred'].append(dict(reference=cid,reason='review_budget'));continue
        choices=[key for key,(symbol,ring) in bodies.items() if supports(p,symbol,ring)]
        if not choices:
            report['rejected'].append(dict(reference=cid,reason='no_supported_symbol'));continue
        plans.append((p,choices))
    assignment=forced_owners({p['text']:choices for p,choices in plans},max_words=max_references)
    report['assignment']=assignment;detections=[]
    for p,choices in plans:
        key=assignment['forced'].get(p['text'])
        if key is None:
            report['rejected'].append(dict(reference=p['text'],reason='ambiguous_global_ownership',candidate_bodies=choices));continue
        symbol,ring=bodies[key];body=testpoint_detection(symbol,p)
        body['bbox']=ring['bbox'];b=body['bbox'];body['centre']=[(b[0]+b[2])/2,(b[1]+b[3])/2]
        body['measured_ring_evidence']=copy.deepcopy(ring)
        detections.append(body)
        report['accepted'].append(dict(reference=p['text'],source_bbox=copy.deepcopy(p['bbox']),
            readings=copy.deepcopy(p['reference_word_readings']),body_bbox=copy.deepcopy(body['bbox']),
            contact=copy.deepcopy(body['pins'][0]['point']),
            ring_bbox_refined=ring is not None))
    return detections,report


def merge_measured_testpoints(detections,rgb,source_proposals):
    """Merge uniquely owned source contacts before wire cuts are constructed."""
    candidates,source=recover_measured_testpoint_claims(rgb,dict(
        image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),proposals=source_proposals))
    result=copy.deepcopy(detections)
    report=dict(added=[],refined=[],deferred=[],source=source)
    counts=Counter(d.get('designator') for d in result)
    for candidate in candidates:
        ref=candidate['designator'];point=candidate['pins'][0]['point']
        if counts[ref]>1:
            report['deferred'].append(dict(reference=ref,reason='duplicate_runtime_identity'));continue
        others=[d for d in result if d.get('designator')!=ref and d.get('type')=='testpoint'
                and any(math.dist(p['point'],point)<=2 for p in d.get('pins',[]))]
        if others:
            report['deferred'].append(dict(reference=ref,reason='contact_owned_by_other_testpoint',
                owners=[d['designator'] for d in others]));continue
        existing=next((d for d in result if d.get('designator')==ref),None)
        if existing is None:
            result.append(copy.deepcopy(candidate));counts[ref]+=1
            report['added'].append(dict(reference=ref,bbox=candidate['bbox'],point=point));continue
        pins=existing.get('pins',[])
        if existing.get('type')!='testpoint' or len(pins)!=1 or str(pins[0]['number'])!='1' or math.dist(pins[0]['point'],point)>2:
            report['deferred'].append(dict(reference=ref,reason='existing_identity_or_contact_conflict'));continue
        before=dict(bbox=copy.deepcopy(existing['bbox']),pins=copy.deepcopy(pins))
        for key in ['bbox','wire_bbox','centre','orientation','pins','text_anchor','measured_ring_evidence']:
            existing[key]=copy.deepcopy(candidate[key])
        report['refined'].append(dict(reference=ref,before=before,bbox=existing['bbox'],point=point))
    return result,report
