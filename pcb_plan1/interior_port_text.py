"""Read an observed horizontal/vertical filled port face without dropping baseline ink."""
import math
import cv2
import numpy as np
from .gray_net_labels import valid_label


def read_interior_port_text(rgb,bbox,recognize,*,boundary_context=False):
    """Return literal two-view consensus only; never insert inferred separators."""
    if len(bbox)!=4 or any(type(x) is not int for x in bbox):
        raise ValueError('Integer observed face bounds required')
    a,b,c,d=bbox
    if not 0<=a<c<=rgb.shape[1] or not 0<=b<d<=rgb.shape[0]:
        raise ValueError('Face outside image')
    if type(boundary_context) is not bool:raise ValueError('Boolean boundary context required')
    if boundary_context:
        a,b,c,d=max(0,a-1),max(0,b-1),min(rgb.shape[1],c+1),min(rgb.shape[0],d+1)
    patch=np.ascontiguousarray(rgb[b:d,a:c]);rotated=patch.shape[0]>patch.shape[1]
    if rotated:patch=np.ascontiguousarray(np.rot90(patch))
    height,width=patch.shape[:2]
    report=dict(label=None,views=[],reason=None,rotated=rotated,separator_rewritten=False,
                context_bbox=[a,b,c,d],boundary_context=boundary_context)
    if width<3*height:return dict(report,reason='unsupported_face_aspect')
    p=patch.astype(np.int16)
    # Keep low-contrast antialiased red baseline strokes. Requiring a dark
    # core discards underscores that are entirely between source pixel rows.
    ink=(p[:,:,0]>p[:,:,1]+8)&(p[:,:,0]>p[:,:,2]+8)
    if boundary_context:
        # Estimate the observed horizontal border/background independently on
        # each row. A darker real underscore can overlap that border; removing
        # its whole connected component would discard the character again.
        reference=np.percentile(p[:,:,1],75,axis=1)
        ink &= p[:,:,1]<reference[:,None]-8
    fill=(p[:,:,0]>220)&(p[:,:,1]>220)&(p[:,:,2]<200)&(abs(p[:,:,0]-p[:,:,1])<15)
    if not fill.any():return dict(report,reason='unobserved_face_fill')
    # Own the caption through actual dark glyph cores, then retain their
    # antialiased connected ink and short baseline strokes. Face borders have
    # no glyph core and cannot shrink or expand the caption by an arbitrary
    # endcap margin.
    seed=(p[:,:,0]>60)&(p[:,:,1]<60)&(p[:,:,2]<60)&ink
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    owned=set(map(int,np.unique(labels[seed])))-{0}
    if not owned:return dict(report,reason='no_inner_text')
    for index in owned:
        x,y,w,h,area=map(int,stats[index])
        if x==0 or y==0 or x+w==width or y+h==height:
            return dict(report,reason='possible_clipped_text')
    core=np.isin(labels,list(owned))
    sx,sy,sw,sh=cv2.boundingRect(core.astype(np.uint8))
    for index in range(1,count):
        if index in owned:continue
        x,y,w,h,area=map(int,stats[index])
        in_line=(sx<=x and x+w<=sx+sw and sy<=y and y+h<=sy+sh)
        baseline=(h<=2 and w<=1.5*sh and
                  (sy+sh-1<=y<=sy+sh+sh/2 or sy-sh/2<=y+h<=sy+1)
                  and sx-2*sh<=x and x+w<=sx+sw+2*sh)
        if in_line or baseline:core[labels==index]=True
    x,y,w,h=cv2.boundingRect(core.astype(np.uint8))
    caption=patch[y:y+h,x:x+w]
    color=tuple(map(int,np.median(p[fill],axis=0)))
    if boundary_context:
        caption=np.where(core[y:y+h,x:x+w,None],caption,np.array(color,dtype=np.uint8))
    padded=cv2.copyMakeBorder(caption,2,2,2,2,cv2.BORDER_CONSTANT,value=color)
    report['text_bounds_canonical']=[x,y,x+w,y+h]
    for name,mode in [('cubic',cv2.INTER_CUBIC),('nearest',cv2.INTER_NEAREST)]:
        result=recognize(cv2.resize(padded,None,fx=4,fy=4,interpolation=mode))
        report['views'].append(dict(view=name,result=result))
    readings=[r['result'] for r in report['views']]
    if not all(isinstance(r,dict) and isinstance(r.get('score'),(int,float)) and
               math.isfinite(r['score']) and .95<=r['score']<=1 and
               isinstance(r.get('text'),str) and valid_label(r['text']) for r in readings):
        return dict(report,reason='weak_or_nonliteral_text')
    if readings[0]['text']!=readings[1]['text']:return dict(report,reason='view_conflict')
    return dict(report,label=readings[0]['text'],reason='literal_consensus')


def read_port_caption(rgb,bbox,recognize):
    """Retry only weak/nonliteral crops; do not overrule credible disagreement."""
    first=read_interior_port_text(rgb,bbox,recognize)
    if first['label'] is not None or first['reason']!='weak_or_nonliteral_text':return first
    second=read_interior_port_text(rgb,bbox,recognize,boundary_context=True)
    credible=[]
    for view in first['views']:
        r=view['result']
        if (isinstance(r,dict) and isinstance(r.get('score'),(int,float)) and
            math.isfinite(r['score']) and r['score']>=.95 and isinstance(r.get('text'),str) and valid_label(r['text'])):
            credible.append(r['text'])
    if second['label'] is not None and any(x!=second['label'] for x in credible):
        second=dict(second,label=None,reason='context_conflicts_with_literal_evidence')
    return dict(second,initial_observation=first)
