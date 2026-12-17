"""Recover resistor bodies with source geometry and literal OCR ownership."""
from collections import Counter
import math
import cv2
import numpy as np
from .source_frame_verification import source_frame_masks
from .source_ground_bodies import centered_stem
from .vision import _iou
from .segment import _gap,classify_designator,is_resistance_value,split_designator

def _boxes(mask):
    contours,tree=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:return
    for i,contour in enumerate(contours):
        if tree[0,i,3]<0:
            continue
        x,y,w,h=cv2.boundingRect(contour)
        if not (5<=h<=45 and 12<=w<=120 and 1.7<=w/h<=5 and
                cv2.contourArea(contour)>=.72*(w-1)*(h-1)):
            continue
        # Sample actual walls through the empty hole's midpoint. Establish
        # the outside edges before checking the opposed outward stems.
        cx,cy=x+(w-1)/2,y+(h-1)/2
        xmid,ymid=round(cx),round(cy)
        if mask[ymid,xmid]:
            continue
        points=[]
        for direction in (-1,1):
            pos=xmid
            while 0<=pos<mask.shape[1] and not mask[ymid,pos]:
                pos+=direction
            if not 0<=pos<mask.shape[1] or abs(pos-xmid)>w:
                break
            # Find the wall thickness away from the centerline so the
            # merged lead cannot extend the estimated body.
            guard=round(cy-h/4)
            if not mask[guard,pos]:
                break
            end=pos
            while 0<=end+direction<mask.shape[1] and mask[guard,end+direction]:
                end+=direction
            if abs(end-pos)>max(2,h/4):
                break
            points.append(end)
        if len(points)!=2:
            continue
        a,c=points
        if not all(centered_stem(mask.T, (y, edge, h, 1, cy, edge), side, 3)
                   for edge, side in ((a, -1), (c, 1))):
            continue
        yield [a,max(0,y-1),c+1,min(mask.shape[0],y+h+1)]

def _observe_bodies(rgb):
    found=[]
    for mask in source_frame_masks(rgb).values():
        for vertical in (False,True):
            data=np.ascontiguousarray(mask.T if vertical else mask,dtype=np.uint8)
            for box in _boxes(data):
                if vertical:box=[box[1],box[0],box[3],box[2]]
                if all(_iou(box,r['bbox'])<.5 for r in found):
                    found.append(dict(bbox=box))
    return found

def _associate(bodies,texts):
    refs=[(split_designator(t['text'])[0],t) for t in texts
          if t['score']>=.95 and classify_designator(split_designator(t['text'])[0])=='r']
    counts=Counter(r for r,_ in refs)
    links=[]
    values={}
    for i,(ref,t) in enumerate(refs):
        if counts[ref]!=1:continue
        a,b,c,d=t['bbox']
        font=d-b
        if font<=0:continue
        for j,body in enumerate(bodies):
            box=body['bbox']
            axis=int(box[3]-box[1]>box[2]-box[0])
            center=(t['bbox'][axis]+t['bbox'][axis+2])/2
            if _gap(t['bbox'],box)<=2*font and box[axis]-font<=center<=box[axis+2]+font:
                links.append((i,j))
        tail=split_designator(t['text'])[1]
        if tail and is_resistance_value(tail):
            values[i]=[(('joined',i),tail)]
            continue
        values[i]=[]
        for k,v in enumerate(texts):
            s=v['text'].strip()
            if v['score']<.95 or not is_resistance_value(s) or s.isdigit():continue
            x,y,z,q=v['bbox']
            if abs((x+z-a-c)/2)<=font and -.5*font<=y-d<=1.5*font and q>b+font:
                values[i].append((('span',k),s))
    by_ref=Counter(i for i,_ in links)
    by_body=Counter(j for _,j in links)
    by_value=Counter(key for group in values.values() for key,_ in group)
    accepted=[]
    for i,j in links:
        if by_ref[i]!=1 or by_body[j]!=1:continue
        ref,text=refs[i]
        available=[v for key,v in values.get(i,[]) if by_value[key]==1]
        accepted.append(dict(reference=ref,bbox=bodies[j]['bbox'],value=available[0] if len(available)==1 else None,
                             source_text=text))
    return accepted

def _opposite_value_box(rgb,item):
    a,b,c,d=item['bbox']
    x,y,r,s=item['source_text']['bbox']
    font=s-y
    if c-a<=d-b or font<=0:return None
    center=(b+d)/2
    if s<=center:
        top,bottom=d,math.ceil(d+2*font)
    elif y>=center:
        top,bottom=math.floor(b-2*font),b
    else:
        return None
    h,w=rgb.shape[:2]
    left,right=max(0,math.floor(a-font)),min(w,math.ceil(c+font))
    if not 0<=top<bottom<=h:return None
    crop=rgb[top:bottom,left:right].astype(np.int16)
    mask=(crop[:,:,2]>crop[:,:,0]+25)&(crop[:,:,2]>crop[:,:,1]+25)
    yy,xx=np.nonzero(mask)
    if not len(xx) or xx.min()==0 or xx.max()==right-left-1 or yy.max()==bottom-top-1:
        return None
    if not mask[yy.min():yy.max()+1].any(axis=1).all():
        return None
    return [left+int(xx.min()),top+int(yy.min()),left+int(xx.max())+1,top+int(yy.max())+1]


def _read_opposite_value(rgb, item, reader):
    bounds = _opposite_value_box(rgb, item)
    if bounds is None or not callable(reader):
        return None
    a, b, c, d = bounds
    crop = rgb[b:d, a:c]
    gray = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    views = [
        cv2.resize(cv2.copyMakeBorder(view, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                     value=(255, 255, 255)),
                   None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for view, scale in ((crop, 4), (gray, 6))
    ]
    try:
        reads = reader(views)
    except (RuntimeError, ValueError, TypeError):
        return None
    if not isinstance(reads, list) or len(reads) != 2:
        return None
    if any(not isinstance(row, dict) or not isinstance(row.get("text"), str)
           or type(row.get("score")) not in (int, float) or not .95 <= row["score"] <= 1
           for row in reads):
        return None
    first, second = [row["text"].strip() for row in reads]
    return first if first == second and is_resistance_value(first) else None


def append_source_resistor_bodies(official, rgb, origin, texts, reader):
    """Append source-owned resistor bodies, leaving electrical output intact."""
    from .edarace_bridge import parse_hypergraph

    if not texts or len(texts) > 4096:
        return []
    bodies = _observe_bodies(rgb)
    if len(bodies) > 128:
        return []
    components = official["components"]
    referenced = set(official["pins"])
    for net in official["nets"].values():
        referenced.update(parse_hypergraph(net.get("hyperGraph")))
    added = []
    for item in _associate(bodies, texts):
        ref = item["reference"]
        if ref in components or any(token == ref or token.startswith(ref + ".") for token in referenced):
            continue
        a, b, c, d = item["bbox"]
        box = [a, origin - d, c, origin - b]
        if any(_iou(box, existing["bbox"]) >= .5 for existing in components.values()):
            continue
        value = item["value"]
        if value is None:
            value = _read_opposite_value(rgb, item, reader)
        if value is None:
            continue
        components[ref] = dict(Name=ref, name=ref, type="r", value=value, bbox=box)
        added.append(ref)
    return added
