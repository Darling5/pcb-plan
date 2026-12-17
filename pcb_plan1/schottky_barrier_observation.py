"""Read a hooked diode body and its two chromatic contacts."""
import math

import numpy as np

from .led_geometry import visible_led_body
from .power import _red_mask


def observe_schottky_barrier(rgb, bbox, points, *, masks=None):
    if len(points)!=2 or abs(points[0][1]-points[1][1])>2:
        return None
    x0,y0,x1,y1 = bbox
    model = visible_led_body(rgb,[x0-4,y0-4,x1+4,y1+4],allow_terminal_hooks=True)
    if not model or model.get("kind")!="filled_diode_terminal_hook_evidence":
        return None
    if masks is None:
        r,g,b = np.moveaxis(rgb.astype(np.int16),2,0)
        masks = (_red_mask(rgb),(g>r+25)&(g>b+20))
    red,green = masks
    measured=[]
    tips = [pin["point"] for pin in model["pins"].values()]
    for point,other in ((tips[0],tips[1]),(tips[1],tips[0])):
        x,y=map(round,point)
        direction=1 if point[0]>other[0] else -1
        candidates=[]
        for yy in range(y-2,y+3):
            for xx in range(x-4,x+5):
                if not (9<=xx<red.shape[1]-9 and 1<=yy<red.shape[0]-1):
                    continue
                inside=xx-direction*np.arange(5)
                outside=xx+direction*np.arange(1,8)
                if red[yy,inside].all() and green[yy,outside].all():
                    candidates.append((xx,yy))
        if not candidates or max(max(col)-min(col) for col in zip(*candidates))>2:
            return None
        measured.append(tuple(float(np.median(col)) for col in zip(*candidates)))
    if not (min(p[0] for p in measured)<model["body_bbox"][0] and
            max(p[0] for p in measured)>model["body_bbox"][2]):
        return None
    left,right=sorted(measured)
    cathode=model["pins"]["pin_1"]["point"]
    k,a=(left,right) if cathode[0]<(left[0]+right[0])/2 else (right,left)
    if max(math.dist(a,b) for a,b in zip((left,right),sorted(points)))>8:
        return None
    return dict(body_bbox=model["body_bbox"], contacts=(k,a))
