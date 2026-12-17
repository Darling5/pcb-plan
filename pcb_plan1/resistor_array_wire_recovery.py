"""Trim an overextended wire to a newly observed array terminal."""
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .pixel_wire_trace import skeletonize, trace_contact


def _follow(skeleton, green, origin, point, side):
    x, y = origin
    trace = trace_contact(skeleton, green, (point[0]-x, point[1]-y), side,
                          allow_measured_bends=True)
    if trace["reason"] != "endpoint" or trace["crossings"] or len(trace["path"]) < 6:
        return []
    return [(a+x,b+y) for a,b in trace["path"]]


def connect_recovered_arrays(document, rgb, y_origin, box_origin, arrays):
    if not arrays:
        return []
    height, width = rgb.shape[:2]
    r,g,b = np.moveaxis(rgb.astype(np.int16),2,0)
    green = (g>r+25) & (g>b+20)
    ink = np.max(rgb,axis=2)<200
    pins = {f"{ref}.{number.removeprefix('pin_')}": (pin["point"]["x"],y_origin-pin["point"]["y"])
            for ref, group in document["pins"].items() for number, pin in group.items()}
    nets = document["nets"]
    owners = defaultdict(set)
    for key, net in nets.items():
        for terminal in parse_hypergraph(net["hyperGraph"], document["components"]):
            owners[terminal].add(key)
    proposed = []
    for ref in arrays:
        a,b,c,d = document["components"][ref]["bbox"]
        left,right = max(0,math.floor(a)-500), min(width,math.ceil(c)+500)
        top,bottom = max(0,math.floor(box_origin-d)-300), min(height,math.ceil(box_origin-b)+300)
        mask = green[top:bottom,left:right]
        skeleton = skeletonize(mask)
        for number in document["pins"][ref]:
            terminal = f"{ref}.{number.removeprefix('pin_')}"
            if owners[terminal]:
                continue
            x,y = pins[terminal]
            side = "left" if x<(a+c)/2 else "right"
            forward = _follow(skeleton,mask,(left,top),(x,y),side)
            if not forward:
                continue
            peers = [key for key, point in pins.items() if key!=terminal and math.dist(point,forward[-1])<=2.5]
            if len(peers)!=1 or len(owners[peers[0]])!=1:
                continue
            peer = peers[0]
            px,py = pins[peer]
            if (side=="left" and px>=x) or (side=="right" and px<=x):
                continue
            backward = _follow(skeleton,mask,(left,top),(px,py),"right" if side=="left" else "left")
            if not backward:
                continue
            u,v = backward[-1]
            lo,hi = sorted((round(x),u))
            if not (1<=v<height-1 and 0<=lo<=hi<width and abs(u-x)<=4 and abs(v-y)<=1.5):
                continue
            if not ink[v-1:v+2,lo:hi+1].any(axis=0).all():
                continue
            if len(set(forward)&set(backward))<.98*max(len(forward),len(backward)):
                continue
            simple = cv2.approxPolyDP(np.asarray(forward,dtype=np.float32),1.2,False).reshape(-1,2)
            if len(simple)<2 or abs(simple[1,1]-y)>2:
                continue
            next_point = (float(simple[1,0]), y_origin-float(simple[1,1]))
            if len(simple)==2:
                next_point = (px,y_origin-py)
            y_out = y_origin-y
            key = next(iter(owners[peer]))
            choices = []
            for edge_id, edge in nets[key]["edges"].items():
                for index,point in enumerate(edge):
                    other = edge[1-index]
                    if (a<=point["x"]<=c and b<=point["y"]+box_origin-y_origin<=d and
                            abs(point["y"]-y_out)<=2 and
                            math.dist((other["x"],other["y"]),next_point)<=3):
                        choices.append((edge_id,index))
            if len(choices)==1:
                edge_id,index = choices[0]
                proposed.append((key,edge_id,index,terminal,peer,(x,y_out)))
    claims = Counter((row[0],row[1]) for row in proposed)
    changes = []
    for key,edge_id,index,terminal,peer,(x,y) in proposed:
        if claims[key,edge_id]!=1:
            continue
        net = nets[key]
        net["edges"][edge_id][index] = dict(x=x,y=y)
        refs = parse_hypergraph(net["hyperGraph"],document["components"])
        net["hyperGraph"] = "(" + ",".join([*refs,terminal]) + ")"
        changes.append(dict(net=key,pin=terminal,peer=peer,edge=edge_id))
    return changes
