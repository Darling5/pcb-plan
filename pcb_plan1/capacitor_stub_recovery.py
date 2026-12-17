"""Recover a measured capacitor contact and its missing short junction stub."""
import math
from collections import defaultdict

import numpy as np

from .edarace_bridge import parse_hypergraph
from .observed_passive_contacts import observe_capacitor_contacts
from .power import _red_mask


def recover_capacitor_stubs(document, rgb, y_origin, box_origin):
    components, pins, nets = (document[key] for key in ("components", "pins", "nets"))
    owners = defaultdict(set)
    for key, net in nets.items():
        for ref in parse_hypergraph(net["hyperGraph"], components):
            owners[ref].add(key)

    eligible = []
    for ref, component in components.items():
        group = pins.get(ref,{})
        if component["type"] != "c" or len(group)!=2:
            continue
        keys = [owners[ref+"."+k.removeprefix("pin_")] for k in group]
        if any(len(group)!=1 for group in keys):
            continue
        net_ids = [next(iter(group)) for group in keys]
        if len(set(net_ids))==2 and sum(bool(nets[key]["edges"]) for key in net_ids)==1:
            eligible.append((ref,group,net_ids))
    if not eligible:
        return []

    models = observe_capacitor_contacts(rgb,_red_mask(rgb),complete_plate_gap_bounds=True)
    r,g,b = np.moveaxis(rgb.astype(np.int16),2,0)
    green = (g>r+25) & (g>b+20)
    height,width = green.shape
    changes = []
    for ref,group,net_ids in eligible:
        a,b,c,d = components[ref]["bbox"]
        center = ((a+c)/2,box_origin-(b+d)/2)
        local = [row for row in models if math.dist(center,row["center"])<=3]
        if len(local)!=1:
            continue
        model = local[0]
        axis = int(model["orientation"]=="v")
        cross = 1-axis
        points = [(p["point"]["x"],y_origin-p["point"]["y"]) for p in group.values()]
        order = sorted(range(2),key=lambda i:points[i][axis])
        contacts = [None,None]
        for index,point in zip(order, sorted(model["contacts"],key=lambda p:p[axis])):
            contacts[index] = point
        if any(abs(p[cross]-q[cross])>2 or not 8<=abs(p[axis]-q[axis])<=25
               for p,q in zip(points,contacts)):
            continue
        if not points[order[0]][axis]<contacts[order[0]][axis]<contacts[order[1]][axis]<points[order[1]][axis]:
            continue
        index = next(i for i,key in enumerate(net_ids) if nets[key]["edges"])
        tx,ty = contacts[index]
        source = (tx,y_origin-ty)
        direction = 1 if points[index][axis]>contacts[index][axis] else -1
        candidates = []
        for key,net in nets.items():
            for edge in net["edges"].values():
                q,p = [(point["x"],point["y"]) for point in edge]
                if abs(q[axis]-p[axis])>1:
                    continue
                if not min(q[cross],p[cross])+4<source[cross]<max(q[cross],p[cross])-4:
                    continue
                anchor = [*source]
                anchor[axis] = (q[axis]+p[axis])/2
                gx,gy = round(anchor[0]),round(y_origin-anchor[1])
                if not (2<=gx<width-2 and 2<=gy<height-2):
                    continue
                dst = (gx,gy)
                span = direction*(dst[axis]-contacts[index][axis])
                if not 6<=span<=25 or math.dist(dst,points[index])>4:
                    continue
                offsets = round(contacts[index][axis])+direction*np.arange(1,round(span)+1)
                if axis:
                    continuous = green[offsets,round(tx)].all()
                else:
                    continuous = green[round(ty),offsets].all()
                if continuous and green[gy-2:gy+3,gx-2:gx+3].sum()>=20:
                    candidates.append((key,anchor))
        if len(candidates)!=1 or candidates[0][0]!=net_ids[index]:
            continue
        key,anchor = candidates[0]
        net = nets[key]
        number = len(net["edges"])+1
        while f"edge_{number}" in net["edges"]:
            number += 1
        net["edges"][f"edge_{number}"] = [dict(x=x,y=y) for x,y in (source,anchor)]
        for pin,(x,y) in zip(group.values(),contacts):
            pin["point"] = dict(x=x,y=y_origin-y)
        changes.append(dict(component=ref,net=key,edge=f"edge_{number}"))
    return changes
