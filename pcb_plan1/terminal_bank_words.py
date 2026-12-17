"""Whole-component text proposals in measured terminal cells, no wire erasure."""
import hashlib
import math

import cv2
import numpy as np


def label_components(rgb):
    """Global CC extents prove a viewport did not clip a selected glyph."""
    p=np.asarray(rgb).astype(np.int16);dark=p.min(2)<225
    masks=[(p.max(2)<160)&(p.max(2)-p.min(2)<=25),
           dark&(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20),
           dark&(p[:,:,1]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,0]+20),
           dark&(p[:,:,2]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,1]+20)]
    result=[]
    for family,mask in zip(['neutral','red','teal','blue'],masks):
        _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
        for x,y,w,h,area in stats[1:]:
            if area<1 or h<1:continue
            result.append(dict(family=family,bbox=[int(x),int(y),int(x+w),int(y+h)],area=int(area)))
    return result


def _row_groups(components,top,bottom,left,right):
    selected=[c for c in components if top<=c['bbox'][1] and c['bbox'][3]<=bottom
              and left<=c['bbox'][0] and c['bbox'][2]<=right]
    groups=[]
    for family in ['neutral','red','teal','blue']:
        glyphs=sorted([c for c in selected if c['family']==family and c['bbox'][3]-c['bbox'][1]>=2],key=lambda c:c['bbox'][0])
        for glyph in glyphs:
            box=glyph['bbox'];height=box[3]-box[1];possible=[]
            for group in groups:
                if group['family']!=family:continue
                last=group['glyphs'][-1]['bbox'];font=float(np.median([g['bbox'][3]-g['bbox'][1] for g in group['glyphs']]))
                overlap=max(0,min(box[3],last[3])-max(box[1],last[1]))
                if 0<=box[0]-last[2]<=max(height,font) and overlap>=.4*min(height,last[3]-last[1]):possible.append(group)
            if len(possible)>1:continue
            if possible:possible[0]['glyphs'].append(glyph)
            else:groups.append(dict(family=family,glyphs=[glyph]))
    for glyph in [c for c in selected if c['bbox'][3]-c['bbox'][1]<2]:
        a,b,c,d=glyph['bbox'];owners=[]
        for group in groups:
            if group['family']!=glyph['family']:continue
            boxes=[g['bbox'] for g in group['glyphs']];x1,y1,x2,y2=min(g[0] for g in boxes),min(g[1] for g in boxes),max(g[2] for g in boxes),max(g[3] for g in boxes)
            font=y2-y1;gap=max(0,x1-c,a-x2)
            if gap<=font and y1-.4*font<=b and d<=y2+.4*font:owners.append(group)
        if len(owners)==1:owners[0]['glyphs'].append(glyph)
    for group in groups:
        boxes=[g['bbox'] for g in group['glyphs']]
        group['bbox']=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    return groups


def terminal_word_views(rgb,body,bank,slot,components,*,kind):
    if kind not in ['number','name']:raise ValueError('Terminal word role must be number or name')
    side=bank['side']
    if side not in ['left','right']:return None
    walls=body['frame']['walls'];stroke=body['frame']['stroke_width'];x,y=slot['point']
    siblings=bank['slots'];ys=[p['point'][1] for p in siblings];before=[v for v in ys if v<y-2*stroke];after=[v for v in ys if v>y+2*stroke]
    pitch=bank['pitch']
    if pitch is None or pitch<3*stroke:return None
    outer=walls['left'][0] if side=='left' else walls['right'][1]
    if kind=='number':
        # Drawings place numbers either above or level with the lead. Whole
        # global components keep the neighbouring row from being clipped in.
        top=max(walls['top'][1],y-pitch+stroke,max(before)+stroke if before else walls['top'][1]);bottom=min(walls['bottom'][0],y+.45*pitch)
        left,right=min(x,outer),max(x,outer)
        # Select whole global glyphs, not a fragment cut out of a crop. Search
        # adjacent space too, so a word crossing the column is rejected whole.
        search_left,search_right=((max(0,left-2*pitch),walls['left'][0]) if side=='left'
                                  else (walls['right'][1],min(rgb.shape[1],right+2*pitch)))
        groups=_row_groups(components,top,bottom,search_left,search_right)
        candidates=[g for g in groups if left<=(g['bbox'][0]+g['bbox'][2])/2<=right
                    and left<=g['bbox'][0] and g['bbox'][2]<=right]
    else:
        top=max(walls['top'][1],y-.6*pitch);bottom=min(walls['bottom'][0],y+.6*pitch)
        middle=(walls['left'][1]+walls['right'][0])/2
        opposing=any(b['side']==('right' if side=='left' else 'left') for b in body['banks'])
        left,right=(walls['left'][1],middle if opposing else walls['right'][0]) if side=='left' else (middle if opposing else walls['left'][1],walls['right'][0])
        groups=_row_groups(components,top,bottom,walls['left'][1],walls['right'][0])
        candidates=[g for g in groups if left<=g['bbox'][0] and g['bbox'][2]<=right]
        if candidates:
            distances=[abs((g['bbox'][1]+g['bbox'][3])/2-y) for g in candidates];best=min(distances)
            candidates=[g for g,d in zip(candidates,distances) if d<=best+stroke]
    if len(candidates)!=1:return None
    group=candidates[0];a,b,c,d=group['bbox'];font=d-b
    if font>pitch or c-a>12*font or c-a<1:return None
    # A complete component is not automatically a complete word: a nearby
    # letter/subscript cut out by a cell boundary must make us abstain.
    for other in components:
        if other['family']!=group['family'] or any(other is g for g in group['glyphs']):continue
        x1,y1,x2,y2=other['bbox'];gap=max(0,a-x2,x1-c);overlap=max(0,min(d,y2)-max(b,y1))
        # The measured frame is a real barrier between external numbers and
        # internal names. Text across it does not extend the same word.
        if kind=='name' and (x2<=walls['left'][0] or x1>=walls['right'][1]):continue
        if kind=='number' and (side=='left' and x1>=walls['left'][1] or side=='right' and x2<=walls['right'][0]):continue
        if gap<=font and y2-y1<=2*font and overlap>=.4*min(font,y2-y1):return None
    # Padding comes from real pixels. Frame/lead pixels remain in the OCR
    # context if adjacent; no structural stroke is erased to manufacture text.
    a1,b1=max(0,a-1),max(0,b-1);c1,d1=min(rgb.shape[1],c+1),min(rgb.shape[0],d+1)
    raw=rgb[b1:d1,a1:c1].copy();views=[cv2.resize(cv2.copyMakeBorder(raw,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255)),None,fx=4,fy=4,interpolation=mode)
        for mode in [cv2.INTER_CUBIC,cv2.INTER_NEAREST]]
    proof=dict(glyph_bounds=[a,b,c,d],bounds=[a1,b1,c1,d1],ink_family=group['family'],
        whole_global_components=True,source_pixels_modified=False,source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
        role=kind,observed_lead_endpoint=list(slot['point']),identity_authorized=False)
    return views,proof
