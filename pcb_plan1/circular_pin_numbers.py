"""Source glyph consensus beside observed leads, without package ordering."""
import math
from collections import Counter
import cv2
import numpy as np
from .power import _red_mask


def read_circular_pin_numbers(rgb, body, observation, reader):
    contacts = observation.get('contacts', [])
    if len(contacts) > 16:
        raise ValueError('Bounded source contact inventory required')
    result = dict(accepted=[],deferred=[],readings=[],views=0,
                  electrical_contacts_authorized=False)
    cx, cy = body['centre']; radius = body['radius']
    jobs = []; slots = []
    for index, contact in enumerate(contacts):
        x, y = contact['position']; side = contact['side']
        horizontal = side in ('left', 'right')
        sign = 1 if side in ('right', 'bottom') else -1
        along, across = (cx, cy) if horizontal else (cy, cx)
        transverse, endpoint = (y, x) if horizontal else (x, y)
        if abs(transverse-across) >= radius:
            continue
        rim = along+sign*math.sqrt(radius*radius-(transverse-across)**2)
        lo, hi = sorted([rim+sign*3, endpoint-sign*3])
        a, d = math.floor(transverse-.6*radius), math.ceil(transverse+.6*radius)
        box = [math.floor(lo), a, math.ceil(hi), d] if horizontal else [a, math.floor(lo), d, math.ceil(hi)]
        x1,y1,x2,y2 = box
        if not (0 <= x1 < x2 <= rgb.shape[1] and 0 <= y1 < y2 <= rgb.shape[0]):
            continue
        mask = _red_mask(rgb[y1:y2,x1:x2])
        # Isolate text from the already measured lead for OCR only. The source
        # contact positions and the physical mask are never changed.
        if horizontal:
            mask[abs(np.arange(y1,y2)-transverse)<=2,:] = False
        else:
            mask[:,abs(np.arange(x1,x2)-transverse)<=2] = False
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        glyphs=[]
        for label in range(1,n):
            gx,gy,gw,gh,area = map(int,stats[label])
            if gx <= 0 or gy <= 0 or gx+gw >= mask.shape[1] or gy+gh >= mask.shape[0]:
                continue
            if area < 5 or min(gw,gh)<3:
                continue
            glyphs.append((label,gx,gy,gw,gh))
        if len(glyphs) != 1:
            result['deferred'].append(dict(contact=index,reason='non_unique_source_glyph',count=len(glyphs)))
            continue
        label,gx,gy,gw,gh = glyphs[0]
        patch=np.full((gh,gw,3),255,np.uint8)
        patch[labels[gy:gy+gh,gx:gx+gw]==label]=0
        slots.append(dict(contact=index,bbox=[x1+gx,y1+gy,x1+gx+gw,y1+gy+gh],offset=len(jobs)))
        for rotation in range(4):
            turned=np.ascontiguousarray(np.rot90(patch,rotation))
            turned=cv2.copyMakeBorder(turned,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
            for interpolation in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):
                jobs.append(cv2.resize(turned,None,fx=3,fy=3,interpolation=interpolation))
            # Keep the original antialiased colour glyph as a third view.
            # Thresholding a tiny digit can remove its curved extremities.
            original=rgb[y1+gy:y1+gy+gh,x1+gx:x1+gx+gw]
            original=np.ascontiguousarray(np.rot90(original,rotation))
            original=cv2.copyMakeBorder(original,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
            jobs.append(cv2.resize(original,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC))
    if not jobs:
        return result
    reads=reader(jobs)
    if not isinstance(reads,list) or len(reads)!=len(jobs):
        raise ValueError('Circular glyph OCR count mismatch')
    result['views']=len(jobs); result['readings']=reads
    pending=[]
    for slot in slots:
        tokens=[]
        for rotation in range(4):
            views=reads[slot['offset']+3*rotation:slot['offset']+3*rotation+3]
            strong=[str(p.get('text','')).strip() for p in views
                    if isinstance(p.get('score'),(float,int)) and math.isfinite(p['score'])
                    and .95<=p['score']<=1]
            if len(strong)>=2 and len(set(strong))==1:
                token=strong[0]
                if token in '123456789' and len(token)==1:
                    tokens.append(token)
        if len(set(tokens))==1:
            pending.append(dict(contact=slot['contact'],number=tokens[0],glyph_bbox=slot['bbox'],
                                position=contacts[slot['contact']]['position']))
        else:
            result['deferred'].append(dict(contact=slot['contact'],reason='source_number_disagreement',tokens=tokens))
    counts=Counter(p['number'] for p in pending)
    result['accepted']=[p for p in pending if counts[p['number']]==1]
    result['deferred'].extend(dict(contact=p['contact'],reason='duplicate_source_number')
                              for p in pending if counts[p['number']]!=1)
    return result
