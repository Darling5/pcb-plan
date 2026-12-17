"""Physical horizontal IC number-column observations, not identity repairs."""
import math

import cv2

from .pin_bank_numbers import number_views
from .power import _red_mask
from .green_wire_layer import observed_red_cores


def uniquely_owned_slots(slots, pins, tolerance=3):
    """Keep only mutual one-to-one physical claims; do not infer missing rows."""
    pin_choices = {key:[i for i,s in enumerate(slots) if math.dist(point,s['point'])<=tolerance]
                   for key,point in pins.items()}
    owners = {i:[key for key,choices in pin_choices.items() if i in choices] for i in range(len(slots))}
    return {key:slots[choices[0]] for key,choices in pin_choices.items()
            if len(choices)==1 and len(owners[choices[0]])==1}


def column_views(rgb, box, slot, siblings):
    side = slot.get('side')
    if side not in {'left','right'}:
        return None
    x,y = slot['point']
    edge = box[0] if side == 'left' else box[2]
    if (side == 'left' and x >= edge) or (side == 'right' and x <= edge):
        return None
    gaps = [abs(other['point'][1]-y) for other in siblings if other.get('side') == side
            and abs(other['point'][1]-y) > 2]
    if not gaps:
        return None
    pitch = min(gaps)
    if not math.isfinite(pitch) or pitch < 8:
        return None
    left,right = math.ceil(min(x,edge))+2,math.floor(max(x,edge))-2
    if right-left < 5:
        return None
    result = number_views(rgb,{'pitch':pitch},{'a':left,'b':right,'start':[x,y]})
    if result is not None:
        result['side'] = side
        result['pitch'] = pitch
        result['electrical_repair_authorized'] = False
        result['identity_repair_authorized'] = False
    return result


def separated_column_views(rgb, box, slot, siblings, *, cores=None):
    """Observe a column after removing only a measured closed-box wall.

    Pixel ownership at a touching glyph remains ambiguous: these views never
    authorize a pin rename or claim to reconstruct occluded glyph strokes.
    """
    side = slot.get('side')
    if side not in {'left','right'}:
        return None
    if cores is None:
        cores = observed_red_cores(rgb,[box])
    if list(box) not in cores:
        return None
    x,y = slot['point']
    edge = box[0] if side == 'left' else box[2]
    if (side == 'left' and x >= edge) or (side == 'right' and x <= edge):
        return None
    gaps = [abs(s['point'][1]-y) for s in siblings if s.get('side') == side and abs(s['point'][1]-y)>2]
    if not gaps or min(gaps)<8:
        return None
    pitch = min(gaps)
    a,b = max(0,math.floor(edge)-3),min(rgb.shape[1],math.ceil(edge)+4)
    top,bottom = math.ceil(box[1])+3,math.floor(box[3])-3
    if bottom-top<16 or not 0<=top<bottom<=rgb.shape[0]:
        return None
    support = _red_mask(rgb[top:bottom,a:b]).mean(axis=0)
    walls = [a+i for i,v in enumerate(support) if v>=.9]
    if not walls or len(walls)>5 or walls[-1]-walls[0]+1!=len(walls):
        return None
    # Include a stroke-width margin beyond the measured terminal so a digit
    # starting beside that terminal is not itself cut by the observation crop.
    pad=max(3,len(walls))
    left,right = ((math.floor(x)-pad,b) if side=='left' else (a,math.ceil(x)+pad+1))
    top,bottom = math.floor(y-.85*pitch),math.floor(y)
    if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:
        return None
    crop = rgb[top:bottom,left:right].copy()
    red = _red_mask(crop)
    removed = 0
    for column in walls:
        if left<=column<right:
            mask=red[:,column-left].astype(bool)
            removed += int(mask.sum())
            crop[mask,column-left]=255
    result = number_views(crop,{'pitch':pitch},{'a':0,'b':crop.shape[1]-1,'start':[0,crop.shape[0]]})
    if result is None:
        return None
    # A wide row gap must not silently discard a shorter aligned digit.
    gx,gy,gr,gb=result['glyph_bounds']
    _,_,stats,_=cv2.connectedComponentsWithStats(_red_mask(crop).astype('uint8'),8)
    for xx,yy,width,height,area in stats[1:]:
        outside=xx<gx or yy<gy or xx+width>gr or yy+height>gb
        overlap=max(0,min(yy+height,gb)-max(yy,gy))
        if (outside and area>=3 and height>=3 and overlap>=.5*height
                and abs(yy+height-gb)<=max(2,.15*(gb-gy))):
            return None
    for key in ('bounds','glyph_bounds'):
        p=result[key]
        result[key]=[p[0]+left,p[1]+top,p[2]+left,p[3]+top]
    result.update(side=side,pitch=pitch,wall_columns=walls,removed_structural_pixels=removed,
                  glyph_integrity_proven=False,identity_repair_authorized=False,electrical_repair_authorized=False)
    return result
