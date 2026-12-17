"""Intact terminal word proposals whose font scale is measured from pixels.

The complete measured lead bank bounds each row. It does not set the minimum
character height. This helper authorizes neither identity nor topology edits.
"""
import math
import hashlib

import cv2
import numpy as np

from .green_wire_layer import observed_red_cores
from .observed_pin_number_review import intact_number_views
from .power import _red_mask
from .lead_owned_words import word_views


def terminal_glyph_views(rgb,box,slot,siblings,*,cores=None):
    if slot.get('side') not in ('left','right'):return None
    if cores is None:cores=observed_red_cores(rgb,[box])
    if list(box) not in cores:return None
    x,y=slot['point'];a,b,c,d=box;side=slot['side'];edge=a if side=='left' else c
    if not b<y<d or not (x<edge if side=='left' else x>edge):return None
    bank=[s for s in siblings if s.get('side')==side]
    if sum(math.dist(s['point'],slot['point'])<=2 for s in bank)!=1:return None
    previous=[s['point'][1] for s in bank if s['point'][1]<y-2]
    left,right=((math.ceil(x)+2,math.floor(edge)-2) if side=='left'
                else (math.ceil(edge)+2,math.floor(x)-2))
    top=max(math.ceil(b)+2,math.ceil(max(previous))+2 if previous else math.ceil(b)+2)
    bottom=math.ceil(y)
    if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:return None
    mask=_red_mask(rgb[top:bottom,left:right]).astype('uint8')
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    glyphs=[]
    for xx,yy,width,height,area in stats[1:]:
        if area<3 or height<3:continue
        # Complete source components only: no wall deletion or clipped letters.
        if xx==0 or yy==0 or xx+width==mask.shape[1] or yy+height==mask.shape[0]:return None
        glyphs.append((int(xx),int(yy),int(xx+width),int(yy+height)))
    if not glyphs:return None
    heights=[g[3]-g[1] for g in glyphs];font=float(np.median(heights))
    if max(heights)>2*min(heights):return None
    if max(g[3] for g in glyphs)-min(g[3] for g in glyphs)>max(2,.2*font):return None
    ordered=sorted(glyphs)
    if any(q[0]-p[2]>1.5*font for p,q in zip(ordered,ordered[1:])):return None
    bounds=[left,top,right,bottom]
    glyph=[left+min(g[0] for g in glyphs),top+min(g[1] for g in glyphs),
           left+max(g[2] for g in glyphs),top+max(g[3] for g in glyphs)]
    intact=intact_number_views(rgb,dict(bounds=bounds,glyph_bounds=glyph,wall_columns=[]))
    if intact is None:return None
    views,proof=intact
    proof.update(bounds=bounds,measured_glyph_height=font,
                 row_bounded_by_complete_leads=True,identity_repair_authorized=False)
    return views,proof


def terminal_name_views(rgb,box,slot,siblings):
    """Propose a whole interior word separately from the number's font/grid."""
    side=slot.get('side')
    if side not in ('left','right'):return None
    a,b,c,d=box;x,y=slot['point']
    bank=[s for s in siblings if s.get('side')==side]
    if sum(math.dist(s['point'],slot['point'])<=2 for s in bank)!=1:return None
    before=[s['point'][1] for s in bank if s['point'][1]<y-2]
    after=[s['point'][1] for s in bank if s['point'][1]>y+2]
    top=max(math.ceil(b)+2,math.ceil((max(before)+y)/2) if before else math.ceil(b)+2)
    bottom=min(math.floor(d)-2,math.floor((min(after)+y)/2) if after else math.floor(d)-2)
    left,right=math.ceil(a)+2,math.floor(c)-2
    if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:return None
    crop=rgb[top:bottom,left:right];pixels=crop.astype(np.int16)
    ink=((pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,2]>pixels[:,:,0]+25)&(pixels.max(2)<225))|(pixels.max(2)<100)
    _,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype('uint8'),8)
    major=[(i,int(yy),int(height)) for i,(_,yy,_,height,area) in enumerate(stats[1:],1)
           if area>=3 and height>=4 and abs(top+yy+height/2-y)<=height]
    if not major:return None
    font=float(np.median([h for _,_,h in major]))
    bottoms=[yy+h for _,yy,h in major]
    if max(bottoms)-min(bottoms)>max(2,.2*font):return None
    first=min(yy for _,yy,_ in major);last=max(bottoms)
    ids=[i for i,(_,yy,_,height,area) in enumerate(stats[1:],1)
         if area>=1 and first-.2*font<=yy and yy+height<=last+.2*font]
    ink &= np.isin(labels,ids)
    proposal=word_views(rgb,[left,top,right,bottom],near_edge=side,owned_ink=ink)
    if proposal is None:return None
    ga,gb,gc,gd=proposal['glyph_bounds']
    if not left<ga<gc<right or not top<gb<gd<bottom:return None
    raw=rgb[gb-1:gd+1,ga-1:gc+1].copy()
    mono=cv2.cvtColor(cv2.threshold(cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],cv2.COLOR_GRAY2RGB)
    views=[cv2.resize(cv2.copyMakeBorder(v,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255)),
                      None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for v in (raw,mono)]
    proof=dict(bounds=[left,top,right,bottom],glyph_bounds=[ga,gb,gc,gd],
               source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
               unmodified_source_glyph=True,identity_repair_authorized=False)
    return views,proof
