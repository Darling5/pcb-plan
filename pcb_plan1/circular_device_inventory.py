"""Image-only closed circular enclosure proposals; no class or terminal IDs."""
import math
import cv2
import numpy as np
from .power import _red_mask


def _source_circle_support(mask,cx,cy,radius,cosines,sines,tolerance):
    """Unsupported off-canvas probes are false, never clipped or wrapped."""
    height,width=mask.shape;support=np.zeros(len(cosines),bool)
    for offset in np.linspace(-tolerance,tolerance,5):
        xx=np.rint(cx+(radius+offset)*cosines).astype(int)
        yy=np.rint(cy+(radius+offset)*sines).astype(int)
        valid=(xx>=0)&(xx<width)&(yy>=0)&(yy<height)
        support[valid]|=mask[yy[valid],xx[valid]].astype(bool)
    return support


def _refine_source_circle(mask,cx,cy,radius):
    margin=max(3,.15*radius);height,width=mask.shape
    a=max(0,math.floor(cx-radius-margin));b=max(0,math.floor(cy-radius-margin))
    c=min(width,math.ceil(cx+radius+margin+1));d=min(height,math.ceil(cy+radius+margin+1))
    yy,xx=np.nonzero(mask[b:d,a:c]);xx=xx+a-cx;yy=yy+b-cy
    distance=np.hypot(xx,yy);selected=abs(distance-radius)<=margin;xx=xx[selected];yy=yy[selected]
    if len(xx)<24:return None
    matrix=np.column_stack([2*xx,2*yy,np.ones(len(xx))]);target=xx*xx+yy*yy;weights=np.ones(len(xx))
    for _ in range(4):
        root=np.sqrt(weights);solution=np.linalg.lstsq(matrix*root[:,None],target*root,rcond=None)[0]
        dx,dy,k=solution;radicand=k+dx*dx+dy*dy
        if radicand<=0:return None
        r=math.sqrt(radicand);residual=np.hypot(xx-dx,yy-dy)-r
        spread=max(1,1.4826*float(np.median(abs(residual-np.median(residual)))))
        weights=np.minimum(1,spread/np.maximum(abs(residual),1e-6))
    if math.hypot(dx,dy)>margin or abs(r-radius)>margin:return None
    return float(cx+dx),float(cy+dy),float(r)


def observe_circular_bodies(rgb,*,max_candidates=128):
    if type(max_candidates) is not int or not 1<=max_candidates<=512:raise ValueError('Bounded circle inventory required')
    height,width=rgb.shape[:2];mask=_red_mask(rgb).astype(np.uint8)
    report=dict(bodies=[],deferred=[],category_resolved=False,electrical_changes=False,reference_labels_used=False)
    if not mask.any():return report
    scale=min(1,1800/max(height,width));view=cv2.resize(mask*255,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST) if scale<1 else mask*255
    minimum=max(3,round(.003*min(view.shape)));maximum=max(minimum+1,min(view.shape)//2-2)
    circles=cv2.HoughCircles(view,cv2.HOUGH_GRADIENT,dp=1,minDist=2*minimum,param1=100,param2=20,minRadius=minimum,maxRadius=maximum)
    report.update(proposal_scale=scale,hough_proposals=0 if circles is None else len(circles[0]))
    if circles is None:return report
    angles=np.arange(144)*2*np.pi/144;cs=np.cos(angles);sn=np.sin(angles)
    for x,y,r in circles[0]:
        cx,cy,radius=float(x/scale),float(y/scale),float(r/scale)
        if cx-radius<2 or cy-radius<2 or cx+radius>=width-2 or cy+radius>=height-2:continue
        tolerance=max(1,1/scale)
        support=_source_circle_support(mask,cx,cy,radius,cs,sn,tolerance)
        if support.mean()<.6:continue
        refined=_refine_source_circle(mask,cx,cy,radius)
        if refined is None:continue
        cx,cy,radius=refined
        if cx-radius<2 or cy-radius<2 or cx+radius>=width-2 or cy+radius>=height-2:continue
        support=_source_circle_support(mask,cx,cy,radius,cs,sn,tolerance)
        # An outline must exist in the original source, including each quadrant;
        # no closing, dilation or painted pixels may manufacture missing arcs.
        if support.mean()<.95 or any(support[i:i+36].mean()<.9 for i in range(0,144,36)):continue
        body=dict(bbox=[cx-radius,cy-radius,cx+radius,cy+radius],centre=[cx,cy],radius=radius,
                  source_outline_support=float(support.mean()),ink_family='red',category=None,
                  designator=None,electrical_contacts_authorized=False)
        if any(math.dist(body['centre'],old['centre'])<min(radius,old['radius'])/2 for old in report['bodies']):continue
        if len(report['bodies'])>=max_candidates:report['deferred'].append(dict(reason='circle_budget'));continue
        report['bodies'].append(body)
    return report
