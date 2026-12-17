"""Emit observed header pins and attach only uniquely owned power leads."""
import copy
import math
from collections import Counter
from itertools import combinations

from .edarace_bridge import parse_hypergraph
from .topology import project, segment_hits


def _overlaps(first, second):
    a,b,c,d = first
    x,y,z,w = second
    return min(c,z)>max(a,x) and min(d,w)>max(b,y)


def append_slender_headers(output, headers, traces, origin, *, box_origin=None):
    box_origin = origin if box_origin is None else box_origin
    parts = output["components"]
    pin_points = [[p["point"]["x"],origin-p["point"]["y"]]
                  for group in output["pins"].values() for p in group.values()]
    counts = Counter(header["designator"] for header in headers)
    candidates = {}
    for header in headers:
        cid = header["designator"]
        if cid in parts or counts[cid]!=1:
            continue
        a,b,c,d = header["bbox"]
        box = [a,box_origin-d,c,box_origin-b]
        if any(_overlaps(box,p["bbox"]) for p in parts.values()):
            continue
        if any(math.dist(pin["point"],point)<=2 for pin in header["pins"] for point in pin_points):
            continue
        candidates[cid] = (header,box)
    conflicts = set()
    for (first,(left,a)),(second,(right,b)) in combinations(candidates.items(),2):
        if (_overlaps(a,b) or any(math.dist(p["point"],q["point"])<=2
                                  for p in left["pins"] for q in right["pins"])):
            conflicts.update((first,second))
    for cid in conflicts:
        del candidates[cid]
    if not candidates:
        return output, []

    edges = {(nid,eid): [[p["x"],origin-p["y"]] for p in edge]
             for nid,net in output["nets"].items() for eid,edge in net["edges"].items()}
    members = {nid: parse_hypergraph(net["hyperGraph"],parts) for nid,net in output["nets"].items()}
    plans = []
    for trace in traces:
        cid = trace["component"]
        if cid not in candidates or trace["overlay_pixels"]:
            continue
        start,end = trace["segment"]
        header,_ = candidates[cid]
        a,b,c,d = header["bbox"]
        if not any(p["number"]==trace["pin"] and p["point"]==start for p in header["pins"]):
            continue
        matches = []
        for key,line in edges.items():
            if project(start,line)[0]>2 or project(end,line)[0]>2:
                continue
            for index in (0,1):
                x,y = line[index]
                reaches_frame = a-2<=x<=c+2 and b-2<=y<=d+2
                limit = 32 if reaches_frame else 22
                if math.dist(end,line[1-index])<=2 and math.dist(start,line[index])<=limit:
                    matches.append((key,index))
        if len(matches)!=1:
            continue
        key,index = matches[0]
        terms = members[key[0]]
        if len(terms)!=1 or parts[terms[0].rsplit(".",1)[0]]["type"] not in {"gnd","v"}:
            continue
        old = edges[key][index]
        interval = [old,start]
        if any(project(p,interval)[0]<=2 for p in pin_points):
            continue
        if any(segment_hits(interval,line) for other,line in edges.items() if other!=key):
            continue
        plans.append((cid,trace["pin"],key,index,start))
    claims = Counter(plan[2] for plan in plans)
    result = copy.deepcopy(output)
    report = []
    for cid,(header,box) in candidates.items():
        model = header["model"]
        result["components"][cid] = {"Name":model,"name":model,"type":"box","value":None,"bbox":box}
        result["pins"][cid] = {"pin_"+p["number"]: {"pinname":"",
            "point":{"x":p["point"][0],"y":origin-p["point"][1]}} for p in header["pins"]}
        report.append({"component":cid,"pins":len(header["pins"]),"attachments":{}})
    reports = {row["component"]:row for row in report}
    for cid,number,key,index,(x,y) in plans:
        if claims[key]!=1:
            continue
        nid,eid = key
        net = result["nets"][nid]
        net["edges"][eid][index] = {"x":x,"y":origin-y}
        net["hyperGraph"] = "(" + ",".join([*members[nid],cid+"."+number]) + ")"
        reports[cid]["attachments"][number] = nid
    return result,report
