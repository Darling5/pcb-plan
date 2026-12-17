"""Locate one complete text row inside a loose OCR box without editing ink."""
import hashlib
import math

import cv2
import numpy as np


def measured_caption_row(rgb,word,*,expanded_colours=False):
    if type(expanded_colours) is not bool:raise ValueError('Expanded caption colours require boolean opt-in')
    a,b,c,d=word['bbox'];height,width=rgb.shape[:2]
    left,top=max(0,math.floor(a)-3),max(0,math.floor(b)-3)
    right,bottom=min(width,math.ceil(c)+3),min(height,math.ceil(d)+3)
    if not left<right or not top<bottom:return None
    crop=rgb[top:bottom,left:right];p=crop.astype(np.int16);dark=(p.min(2)<225) if expanded_colours else (p.max(2)<225)
    masks=[dark&(p[:,:,1]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,0]+20),
           dark&(p[:,:,0]>p[:,:,1]+20)&(p[:,:,2]>p[:,:,1]+20),
           (p.max(2)<130)&(p.max(2)-p.min(2)<=25)]
    families=['teal','magenta','achromatic']
    if expanded_colours:
        blue=dark&(p[:,:,2]>p[:,:,0]+20)&(p[:,:,2]>p[:,:,1]+20)
        masks[0]&=~blue;masks[1]&=~blue
        masks.append(blue);families.append('blue')
    candidates=[];center=(b+d)/2-top
    for family,mask in enumerate(masks):
        _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
        major=[(int(x),int(y),int(w),int(h),int(area)) for x,y,w,h,area in stats[1:] if area>=3 and h>=4]
        groups=[]
        for glyph in sorted(major,key=lambda g:g[1]+g[3]):
            baseline=glyph[1]+glyph[3]
            matches=[g for g in groups if abs(baseline-np.median([q[1]+q[3] for q in g]))<=max(2,.2*glyph[3])]
            if len(matches)>1:return None
            if matches:matches[0].append(glyph)
            else:groups.append([glyph])
        for group in groups:
            first=min(q[1] for q in group);last=max(q[1]+q[3] for q in group);font=float(np.median([q[3] for q in group]))
            if abs((first+last)/2-center)>.6*(last-first):continue
            # Punctuation belongs to the chosen baseline; partial letters from
            # another row do not. Selected components must be fully observed.
            selected=[(int(x),int(y),int(w),int(h)) for x,y,w,h,area in stats[1:]
                      if area>=1 and first-.2*font<=y and y+h<=last+.2*font]
            if not selected:continue
            if any(x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0] for x,y,w,h in selected):continue
            bounds=[left+min(q[0] for q in selected),top+min(q[1] for q in selected),
                    left+max(q[0]+q[2] for q in selected),top+max(q[1]+q[3] for q in selected)]
            candidates.append((family,bounds))
    if len(candidates)!=1:return None
    family,bounds=candidates[0]
    return dict(word,bbox=bounds,recognition_bbox=list(word['bbox']),
                measured_word_extent=dict(ink_family=families[family],
                    source_crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
                    complete_row=True,source_pixels_modified=False))


def complete_caption_neighbourhood(rgb,word):
    """Reject a crop whose apparent last glyph has a nearby continuation.

    The original small margin can end in whitespace before the next digit.
    Reobserve a font-height of horizontal context; never append characters or
    repair the literal from expected labels. Ambiguous context stays unresolved.
    """
    measured=measured_caption_row(rgb,word,expanded_colours=True)
    if measured is None:return None
    a,b,c,d=measured['bbox'];font=d-b
    expanded=dict(word,bbox=[max(0,a-font),b,min(rgb.shape[1],c+font),d])
    context=measured_caption_row(rgb,expanded,expanded_colours=True)
    if context is None:return None
    if max(abs(x-y) for x,y in zip(measured['bbox'],context['bbox']))>2:return None
    return dict(measured,caption_neighbourhood_proof=dict(
        complete=True,checked_bbox=expanded['bbox'],observed_bbox=context['bbox'],
        source_crop_sha256=context['measured_word_extent']['source_crop_sha256'],source_pixels_modified=False))
