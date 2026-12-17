"""Recover measured IC terminal offsets where a red symbol extends the lead."""
import statistics

import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import _red_mask


def recover_direct_red_pin_tips(document, rgb, y_origin, box_origin):
    red = _red_mask(rgb)
    pix = rgb.astype(np.int16)
    green = (pix[:,:,1] > pix[:,:,0]+25) & (pix[:,:,1] > pix[:,:,2]+20)
    height, width = red.shape
    owners = {}
    for key, net in document["nets"].items():
        for terminal in set(parse_hypergraph(net["hyperGraph"])):
            owners.setdefault(terminal, []).append(net)
    changes = []
    for ref, part in document["components"].items():
        if part["type"] != "box":
            continue
        a,b,c,d = part["bbox"]
        for direction,face in ((-1,a),(1,c)):
            bank = []
            for name,pin in document["pins"].get(ref,{}).items():
                x,y = pin["point"]["x"],pin["point"]["y"]
                offset = direction*(x-face)
                box_y = y + box_origin - y_origin
                if 6 <= offset <= 70 and b+3 <= box_y <= d-3:
                    nets = owners.get(ref+"."+name.removeprefix("pin_"),[])
                    if len(nets) == 1:
                        bank.append((offset,x,y,name,pin,nets[0]))
            supported = [item[0] for item in bank if item[5]["edges"]]
            if len(supported) < 2:
                continue
            lead = statistics.median(supported)
            if max(abs(x-lead) for x in supported)>2:
                continue
            for offset,x,y,name,pin,net in bank:
                extra = offset-lead
                if not 6 <= extra <= 25 or net["edges"] or len(parse_hypergraph(net["hyperGraph"]))!=1:
                    continue
                ix,iy = round(x),round(y_origin-y)
                target = face+direction*lead
                lo,hi = sorted((round(target),ix))
                if not (6<=lo<hi<width-6 and 6<=iy<height-6):
                    continue
                if not red[iy-1:iy+2,lo:hi+1].any(axis=0).all() or green[iy-2:iy+3,lo-2:hi+3].any():
                    continue
                # A diagonal or triangular red glyph must be visible at the extended tip.
                sample = red[iy-6:iy+7,ix-6:ix+7]
                if not (sample[:4].any() and sample[-4:].any()):
                    continue
                pin["point"]["x"] = target
                changes.append((ref,name,x,target))
    return changes
