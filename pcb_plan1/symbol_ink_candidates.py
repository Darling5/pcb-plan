"""Type-agnostic source-ink proposals; no OCR, reference labels or templates.

These are candidate regions, not accepted devices. Multi-scale connectivity
retains isolated and compound symbol parts for later ownership verification.
"""
import math

import cv2
import numpy as np

from .power import _red_mask


def propose_symbol_ink(rgb,*,max_candidates=1600):
    if type(max_candidates) is not int or not 1<=max_candidates<=5000:raise ValueError('Bounded candidate budget required')
    mask=_red_mask(rgb).astype('uint8');height,width=mask.shape
    report=dict(candidates=[],deferred=0,red_pixels=int(mask.sum()),input='RGB image only')
    if mask.sum()<3:return report
    distances=cv2.distanceTransform(mask,cv2.DIST_L2,3)
    stroke=float(np.clip(2*np.median(distances[mask.astype(bool)]),1,6))
    radii=sorted({0,math.ceil(stroke),math.ceil(2*stroke),math.ceil(4*stroke)})
    report.update(measured_stroke=stroke,radii=radii)
    seen={};max_extent=.12*min(height,width);min_extent=4*stroke
    for radius in radii:
        expanded=mask if not radius else cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
        _,labels,stats,_=cv2.connectedComponentsWithStats(expanded,8)
        for index,(a,b,w,h,area) in enumerate(stats[1:],1):
            if w>max_extent+2*radius or h>max_extent+2*radius:continue
            selected=(labels[b:b+h,a:a+w]==index)&mask[b:b+h,a:a+w].astype(bool)
            yy,xx=np.nonzero(selected)
            if len(xx)<8:continue
            box=[int(a+xx.min()),int(b+yy.min()),int(a+xx.max()+1),int(b+yy.max()+1)]
            if min(box[2]-box[0],box[3]-box[1])<min_extent or max(box[2]-box[0],box[3]-box[1])>max_extent:continue
            key=tuple(box)
            if key not in seen:seen[key]=dict(bbox=box,ink_area=len(xx),radii=[])
            seen[key]['radii'].append(radius)
    # No type/template score decides what survives this source-only budget.
    ordered=sorted(seen.values(),key=lambda p:(-p['ink_area'],p['bbox']))
    report['deferred']=max(0,len(ordered)-max_candidates)
    report['candidates']=ordered[:max_candidates]
    return report
