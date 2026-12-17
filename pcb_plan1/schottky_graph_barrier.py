"""Isolate a proven hooked diode before the wire graph is built."""
import copy
import math
from collections import Counter

import numpy as np

from .diode_body_barrier import _groups
from .power import _red_mask
from .schottky_barrier_observation import observe_schottky_barrier


def isolate_schottky_bodies(perception, rgb, topology_settings):
    result = perception
    audit = {"committed": [], "rejected": []}
    pixels = rgb.astype(np.int16)
    r,g,b = np.moveaxis(pixels,2,0)
    masks = (_red_mask(rgb), (g>r+25)&(g>b+20))
    for ref, item in perception["components"].items():
        pins = result["pins"].get(ref,{})
        if item["type"]!="d" or set(pins)!={"pin_1","pin_2"}:
            continue
        old = [(pin["point"]["x"],pin["point"]["y"]) for pin in pins.values()]
        model = observe_schottky_barrier(rgb,item["bbox"],old,masks=masks)
        if not model:
            continue
        primitives = [(kind,index,edge) for kind in ("wires","connectors")
                      for index,edge in enumerate(result.get(kind,[]))]
        ends = sorted(old)
        body = [(kind,i) for kind,i,edge in primitives
                if max(math.dist(a,b) for a,b in zip(sorted(edge),ends))<=2]
        outward = []
        for near,other in (ends,ends[::-1]):
            direction = 1 if near[0]>other[0] else -1
            matches = [(kind,i,index) for kind,i,edge in primitives
                       for index,p in enumerate(edge)
                       if math.dist(near,p)<=2 and direction*(edge[1-index][0]-near[0])>=10
                       and abs(edge[1-index][1]-near[1])<=2]
            outward.append(matches)
        if len(body)!=1 or any(len(options)!=1 for options in outward):
            audit["rejected"].append(dict(component=ref,reason="ambiguous_graph_segments",
                                          body=len(body),outer=[len(x) for x in outward]))
            continue

        before = _groups(result,topology_settings)
        terminals = {ref+".1",ref+".2"}
        targets = [group for group in before if terminals<=group]
        if len(targets)!=1:
            continue
        target = targets[0]
        trial = copy.deepcopy(result)
        for options,point in zip(outward,sorted(model["contacts"])):
            kind,index,end = options[0]
            edge = list(trial[kind][index])
            edge[end] = list(point)
            trial[kind][index] = edge
        kind,index = body[0]
        del trial[kind][index]
        for key,point in zip(("pin_1","pin_2"),model["contacts"]):
            trial["pins"][ref][key]["point"] = dict(x=point[0],y=point[1])
        after = _groups(trial,topology_settings)
        parts = [group for group in after if group&target]
        if not (len(parts)==2 and frozenset().union(*parts)==target and
                all(len(part&terminals)==1 for part in parts) and
                Counter(group for group in before if group!=target)==
                Counter(group for group in after if not group&target)):
            audit["rejected"].append(dict(component=ref,reason="partition_guard"))
            continue
        result = trial
        audit["committed"].append(dict(component=ref, contacts=model["contacts"],
                                       partitions=[sorted(group) for group in parts]))
    return result,audit
