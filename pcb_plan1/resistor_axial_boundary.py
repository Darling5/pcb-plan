"""Measure rectangular resistor lead boundaries on the original raster."""
import math
import copy
from collections import Counter, defaultdict

import numpy as np

from .measured_terminal_banks import measured_frame
from .power import _red_mask
from .edarace_bridge import parse_hypergraph
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def observe_resistor_axial_boundaries(output, rgb, origin, *, box_origin=None):
    box_origin = origin if box_origin is None else box_origin
    height, width = rgb.shape[:2]
    red = _red_mask(rgb)
    r, g, b = np.moveaxis(rgb.astype(np.int16), 2, 0)
    green = (g > r + 25) & (g > b + 25)
    report = []
    for ref, part in output["components"].items():
        pins = output["pins"].get(ref, {})
        if part["type"] != "r" or len(pins) != 2:
            continue
        a, b, c, d = part["bbox"]
        box = [a, box_origin-d, c, box_origin-b]
        sizes = [box[2]-box[0], box[3]-box[1]]
        axis = int(sizes[1] > sizes[0])
        across = 1-axis
        if sizes[across] <= 0 or sizes[axis] < 1.5 * sizes[across]:
            continue
        frame = measured_frame(red, box)
        if frame is None:
            continue
        walls = frame["walls"]
        sides = ("left", "right") if axis == 0 else ("top", "bottom")
        points = [(key, [pin["point"]["x"], origin-pin["point"]["y"]]) for key,pin in pins.items()]
        points.sort(key=lambda row: row[1][axis])
        lane = round((points[0][1][across]+points[1][1][across])/2)
        middle = (box[across]+box[across+2])/2
        if abs(lane-middle) > 2 or any(abs(p[across]-lane)>2 for _,p in points):
            continue
        masks = (red.T, green.T) if axis == 0 else (red, green)
        length, breadth = masks[0].shape
        if not 2 <= lane < breadth-2:
            continue
        measured = []
        for (key, old), side, direction in zip(points, sides, (-1, 1)):
            wall = walls[side][0] if direction < 0 else walls[side][1]-1
            stop = round(direction*(old[axis]-wall))
            if not 5 <= stop <= min(64, sizes[axis]*2):
                break
            scan = wall+direction*np.arange(stop+1)
            if scan.min()<0 or scan.max()>=length:
                break
            ink = masks[0][scan, lane-1:lane+2].any(axis=1)
            exits = masks[1][scan, lane-1:lane+2].any(axis=1)
            gap = np.flatnonzero(~ink)
            if not len(gap) or gap[0] < 3:
                break
            start = int(gap[0])
            boundary = next((i for i in range(start,min(start+3,stop-2))
                             if exits[i:i+3].all() and not ink[i:].any()), None)
            if boundary is None or not 3 <= stop-boundary <= 12:
                break
            point = old.copy()
            point[axis] = float(scan[boundary])
            if math.dist(point,old)>12:
                break
            measured.append({"pin":key, "before":old, "point":point})
        if len(measured)==2:
            report.append({"component":ref, "contacts":measured})
    return report


def refine_resistor_axial_boundaries(output, rgb, origin, *, box_origin=None, observations=None):
    def raster(point):
        return [point["x"], origin-point["y"]]

    if observations is None:
        observations = observe_resistor_axial_boundaries(output, rgb, origin, box_origin=box_origin)
    if not observations:
        return output, []
    r, g, b = np.moveaxis(rgb.astype(np.int16), 2, 0)
    green = (g > r + 25) & (g > b + 25)
    blank = np.zeros_like(green)
    owners = defaultdict(list)
    edges = {}
    for nid, net in output["nets"].items():
        for terminal in parse_hypergraph(net["hyperGraph"], output["components"]):
            owners[terminal].append(nid)
        for eid, edge in net["edges"].items():
            edges[nid, eid] = [raster(p) for p in edge]
    pins = {(ref, key): raster(pin["point"])
            for ref, group in output["pins"].items() for key, pin in group.items()}
    plans = []
    for observation in observations:
        ref = observation["component"]
        for row in observation["contacts"]:
            key, old, new = row["pin"], row["before"], row["point"]
            net_ids = owners[ref+"."+key.removeprefix("pin_")]
            if len(net_ids) != 1 or not raw_colour_connected(green, blank, [new, old]):
                continue
            matches = [(edge_key, index) for edge_key, line in edges.items()
                       if edge_key[0] == net_ids[0] for index, point in enumerate(line)
                       if math.dist(point,old)<=1.5]
            if len(matches) != 1:
                continue
            edge_key, index = matches[0]
            near, far = edges[edge_key][index], edges[edge_key][1-index]
            axis = 0 if new[0]!=old[0] else 1
            if (abs(near[1-axis]-far[1-axis])>1 or
                    (far[axis]-near[axis])*(new[axis]-near[axis])>=0):
                continue
            extension = [near,new]
            if any(project(p,extension)[0]<=2 for owner,p in pins.items() if owner!=(ref,key)):
                continue
            if any(segment_hits(extension,line) for other,line in edges.items() if other!=edge_key):
                continue
            plans.append((ref,key,edge_key,index,new))
    claims = Counter(edge for _,_,edge,_,_ in plans)
    if not plans:
        return output, []
    result = copy.deepcopy(output)
    changes = []
    for ref,key,edge,index,new in plans:
        if claims[edge] != 1:
            continue
        nid,eid = edge
        point = {"x":new[0], "y":origin-new[1]}
        result["pins"][ref][key]["point"] = point
        result["nets"][nid]["edges"][eid][index] = point.copy()
        changes.append({"component":ref,"pin":key,"net":nid,"edge":eid,"point":point})
    return (result,changes) if changes else (output,[])


def recover_resistor_ground_leads(output, rgb, origin, observations):
    """Join two isolated terminals across an observed straight green lead."""
    from .green_wire_layer import green_wire_mask

    parts = output["components"]
    nets = output["nets"]
    owners = defaultdict(list)
    isolated = {}
    for nid, net in nets.items():
        members = parse_hypergraph(net["hyperGraph"], parts)
        for member in members:
            owners[member].append(nid)
        if len(members) == 1 and not net["edges"]:
            isolated[members[0]] = nid
    points = {ref + "." + key.removeprefix("pin_"): (p["point"]["x"], origin - p["point"]["y"])
              for ref, pins in output["pins"].items() for key, p in pins.items()}
    grounds = {member: points[member] for member in isolated if member in points
               and parts[member.rsplit(".", 1)[0]]["type"] == "gnd"}
    if not grounds:
        return output, []
    edges = [[(p["x"], origin - p["y"]) for p in edge]
             for net in nets.values() for edge in net["edges"].values()]
    raw, blank = green_wire_mask(rgb)
    blank.fill(False)
    plans = []
    for observation in observations:
        ref = observation["component"]
        for row in observation["contacts"]:
            key = row["pin"]
            terminal = ref + "." + key.removeprefix("pin_")
            if terminal not in isolated or len(owners[terminal]) != 1:
                continue
            old, new = row["before"], row["point"]
            if tuple(old) != points.get(terminal):
                continue
            axis = int(old[1] != new[1])
            targets = []
            for ground, end in grounds.items():
                if len(owners[ground]) != 1 or abs(end[1-axis] - new[1-axis]) > 1:
                    continue
                if (end[axis] - old[axis]) * (old[axis] - new[axis]) <= 0:
                    continue
                if 6 <= math.dist(new, end) <= 32:
                    targets.append((ground, end))
            if len(targets) != 1:
                continue
            ground, end = targets[0]
            lead = [new, end]
            if not raw_colour_connected(raw, blank, lead):
                continue
            if any(project(point, lead)[0] <= 2 for member, point in points.items()
                   if member not in {terminal, ground}):
                continue
            if any(segment_hits(lead, edge) for edge in edges):
                continue
            plans.append((ref, key, terminal, ground, lead))
    claims = Counter(member for _, _, terminal, ground, _ in plans for member in (terminal, ground))
    result = copy.deepcopy(output) if plans else output
    changes = []
    for ref, key, terminal, ground, lead in plans:
        if claims[terminal] != 1 or claims[ground] != 1:
            continue
        if any(segment_hits(lead, other) for _, _, candidate, _, other in plans if candidate != terminal):
            continue
        nid = isolated[ground]
        edge = [{"x": x, "y": origin - y} for x, y in lead]
        result["pins"][ref][key]["point"] = edge[0].copy()
        result["nets"][nid] = {"hyperGraph": f"({terminal},{ground})", "edges": {"edge_1": edge}}
        del result["nets"][isolated[terminal]]
        changes.append({"terminal": terminal, "ground": ground, "net": nid})
    return (result, changes) if changes else (output, [])
