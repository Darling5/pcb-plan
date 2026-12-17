"""Read-only shape alternatives for an existing unmeasured LED assignment."""
import math
import numpy as np
from .small_reference_words import measured_reference_bounds


def owned_led_alternative(rgb,item,red):
    """Propose geometry only; the caller still validates contacts and ownership."""
    from .segment import blobs_of,cluster_blobs,_gap
    from .led_geometry import visible_led_body
    if item.get('type')!='led' or item.get('visible_passive_pins') is True:return None
    reference=item.get('designator');word=measured_reference_bounds(item.get('text_anchor'),reference)
    finite=lambda b:isinstance(b,(list,tuple)) and len(b)==4 and all(
        type(v) in (int,float) and math.isfinite(v) for v in b) and b[0]<b[2] and b[1]<b[3]
    if not finite(word) or max(word[2]-word[0],word[3]-word[1])>160:return None
    height,width=rgb.shape[:2]
    for box in (item.get('bbox'),(item.get('image_cluster') or {}).get('bbox')):
        if not finite(box):return None
        a,b,c,d=map(int,(math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])))
        if not (0<=a<c<=width and 0<=b<d<=height) or red[b:d,a:c].any():return None
    limit=min(64,3*min(word[2]-word[0],word[3]-word[1]))
    a=max(0,math.floor(word[0])-160);b=max(0,math.floor(word[1])-160)
    c=min(width,math.ceil(word[2])+160);d=min(height,math.ceil(word[3])+160)
    blobs,_=blobs_of(red[b:d,a:c].astype(np.uint8),8)
    choices=[]
    for cluster in cluster_blobs(blobs,8):
        x,y,z,w=cluster['bbox'];box=[x+a,y+b,z+a,w+b]
        if max(z-x,w-y)>160 or _gap(box,word)>limit:continue
        model=visible_led_body(rgb,box)
        if model is None or not model.get('symbol_bbox') or _gap(model['body_bbox'],word)>limit:continue
        choices.append(dict(model=model,cluster=dict(bbox=box,members=cluster['members']),
                            agreement_is_not_independent=True))
    return choices[0] if len(choices)==1 else None
