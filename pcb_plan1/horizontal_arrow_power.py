"""Recover inline voltage labels at observed horizontal power arrow contacts."""
import copy
import math
import re
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import raw_voltage_body_contact
from .power_arrow_evidence import arrow_body_candidates
from .topology import project, segment_hits


def _inline_view(rgb, body):
    left, top, right, bottom = body["bbox"]
    span = 4 * (bottom - top)
    x1, x2 = ((max(0, left - span), left) if body["rotation"] == 3
              else (right, min(rgb.shape[1], right + span)))
    pixels = rgb[top:bottom, x1:x2].astype(np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    ink = (green - red > 18) & (blue - red > 18) & (abs(green - blue) < 26)
    y, x = np.where(ink)
    # Require the outer edge of the crop to leave the caption intact.
    if not len(x) or (x.min() == 0 if body["rotation"] == 3 else x.max() == x2 - x1 - 1):
        return None
    mask = np.where(ink[y.min():y.max()+1, x.min():x.max()+1], 0, 255).astype(np.uint8)
    patch = cv2.resize(mask, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    patch = cv2.copyMakeBorder(patch, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)


def recover_header_arrow_power(output, rgb, origin, traces, recognize, *, box_origin=None):
    """Recover a standalone horizontal lead between a header and a voltage arrow."""
    box_origin = origin if box_origin is None else box_origin
    components, pins, nets = (output[key] for key in ("components", "pins", "nets"))
    assigned = {member for net in nets.values() for member in parse_hypergraph(net["hyperGraph"])}
    edges = [[(p["x"], origin - p["y"]) for p in edge]
             for net in nets.values() for edge in net["edges"].values()]
    points = {f"{ref}.{pin.removeprefix('pin_')}": (row["point"]["x"], origin - row["point"]["y"])
              for ref, group in pins.items() for pin, row in group.items()}
    plans = []
    for body in arrow_body_candidates(rgb):
        if body["rotation"] not in (1, 3):
            continue
        a, b, c, d = body["bbox"]
        box = [a, box_origin - d, c, box_origin - b]
        if any(min(box[2], x2) > max(box[0], x1) and min(box[3], y2) > max(box[1], y1)
               for x1, y1, x2, y2 in (part["bbox"] for part in components.values())):
            continue
        contact = raw_voltage_body_contact(rgb, body, measured_green_contact=True)
        if contact is None:
            continue
        tip = contact["point"]
        dx = contact["direction"][0]
        owners = []
        for trace in traces:
            terminal = f"{trace['component']}.{trace['pin']}"
            start, end = trace["segment"]
            if (not trace["overlay_pixels"] and terminal in points and terminal not in assigned
                    and math.dist(points[terminal], start) <= 1
                    and math.dist(end, tip) <= 1 and dx * (start[0] - tip[0]) >= 7):
                owners.append(terminal)
        if len(owners) != 1:
            continue
        terminal = owners[0]
        segment = [points[terminal], tip]
        if any(project(point, segment)[0] <= 2 for key, point in points.items() if key != terminal):
            continue
        if any(segment_hits(segment, edge) for edge in edges):
            continue
        view = _inline_view(rgb, body)
        if view is not None:
            plans.append((terminal, box, segment, view))
    if not plans or len(plans) > 32:
        return output, []
    claims = Counter(row[0] for row in plans)
    readings = recognize([row[-1] for row in plans])
    if len(readings) != len(plans):
        return output, []
    result = copy.deepcopy(output)
    changes = []
    for (terminal, box, segment, _), reading in zip(plans, readings):
        label = reading["text"].strip().upper()
        if (claims[terminal] != 1 or reading["score"] < .98
                or not re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{1,3})?V", label)
                or any(segment_hits(segment, other) for key, _, other, _ in plans if key != terminal)):
            continue
        cid = next(f"∅{n}" for n in range(10001, 10002 + len(result["components"]))
                   if f"∅{n}" not in result["components"])
        net_id = next(f"NET_{n:04d}" for n in range(1, len(result["nets"]) + 2)
                      if f"NET_{n:04d}" not in result["nets"])
        geometry = [{"x": x, "y": origin - y} for x, y in segment]
        result["components"][cid] = dict(Name=cid, name=cid, type="v", value=label, bbox=box)
        result["pins"][cid] = {"pin_1": {"pinname": "Pin1", "point": geometry[1].copy()}}
        result["nets"][net_id] = {"hyperGraph": f"({terminal},{cid}.1)", "edges": {"edge_1": geometry}}
        changes.append({"component": cid, "terminal": terminal, "net": net_id, "value": label})
    return (result, changes) if changes else (output, [])


def recover_horizontal_arrow_power(output, rgb, origin, recognize, *, junctions=(), box_origin=None):
    """Add a voltage only at a uniquely owned, outward wire end."""
    def point(value):
        return [value["x"], origin - value["y"]]

    def encode(value):
        return {"x": float(value[0]), "y": float(origin - value[1])}

    box_origin = origin if box_origin is None else box_origin
    boxes = [c["bbox"] for c in output["components"].values()]
    pins = [point(p["point"]) for group in output["pins"].values() for p in group.values()]
    protected = pins + [j["point"] for j in junctions]
    edges = [(nid, eid, [point(p) for p in edge])
             for nid, net in output["nets"].items() for eid, edge in net["edges"].items()]
    candidates = []
    for body in arrow_body_candidates(rgb):
        if body["rotation"] not in (1, 3):
            continue
        a, b, c, d = body["bbox"]
        if any(min(c, x2) > max(a, x1) and min(d, box_origin-y1) > max(b, box_origin-y2)
               for x1, y1, x2, y2 in boxes):
            continue
        contact = raw_voltage_body_contact(rgb, body, measured_green_contact=True)
        if contact is None:
            continue
        x, y = contact["point"]
        if any(math.dist((x, y), p) <= 2 for p in protected):
            continue
        dx = contact["direction"][0]
        matches = []
        for nid, eid, line in edges:
            if any(abs(p[1]-y) > 2 for p in line):
                continue
            index = min(range(2), key=lambda i: dx * line[i][0])
            near, far = line[index], line[1-index]
            if not (a-2 <= near[0] <= c+2 and dx*(far[0]-x) >= 7):
                continue
            if dx*(near[0]-x) > 2:
                continue
            matches.append((nid, eid, line, index))
        if len(matches) != 1:
            continue
        nid, eid, line, index = matches[0]
        members = parse_hypergraph(output["nets"][nid]["hyperGraph"], output["components"])
        if not members or any(output["components"][p.rsplit(".", 1)[0]]["type"] in {"v", "gnd"}
                              for p in members):
            continue
        interval = [line[index], [x, y]]
        if any(project(p, interval)[0] <= 2 for p in protected):
            continue
        if any(segment_hits(interval, other) for other_nid, other_eid, other in edges
               if (other_nid, other_eid) != (nid, eid)):
            continue
        view = _inline_view(rgb, body)
        if view is not None:
            candidates.append((nid, eid, index, body, contact, members, view))

    if not candidates or len(candidates) > 32:
        return output, []
    readings = recognize([row[-1] for row in candidates])
    result = copy.deepcopy(output)
    changes = []
    for (nid, eid, index, body, contact, members, _), reading in zip(candidates, readings):
        label = reading["text"].strip().upper()
        if reading["score"] < .98 or not re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{1,3})?V", label):
            continue
        if sum(row[0] == nid for row in candidates) != 1:
            continue
        number = 10001
        while f"∅{number}" in result["components"]:
            number += 1
        cid = f"∅{number}"
        a, b, c, d = body["bbox"]
        result["components"][cid] = {"Name": cid, "name": cid, "type": "v", "value": label,
                                     "bbox": [a, box_origin-d, c, box_origin-b]}
        endpoint = encode(contact["point"])
        result["pins"][cid] = {"pin_1": {"pinname": "Pin1", "point": endpoint}}
        net = result["nets"][nid]
        net["edges"][eid][index] = endpoint.copy()
        net["hyperGraph"] = "(" + ",".join([*members, cid + ".1"]) + ")"
        changes.append({"component": cid, "net": nid, "value": label, "contact": contact})
    return result, changes


def restore_horizontal_arrow_plus(output, rgb, origin, recognize, *, box_origin=None):
    """Restore a printed plus on an already owned horizontal voltage arrow."""
    box_origin = origin if box_origin is None else box_origin
    arrows = [body for body in arrow_body_candidates(rgb) if body["rotation"] in (1,3)]
    plans, views = [], []
    for ref, part in output["components"].items():
        value = part.get("value")
        if part["type"]!="v" or not isinstance(value,str) or not re.fullmatch(r"\d{1,3}(?:\.\d{1,3})?V",value):
            continue
        pin = output["pins"].get(ref,{}).get("pin_1")
        if pin is None:
            continue
        a,b,c,d = part["bbox"]
        box = [a,box_origin-d,c,box_origin-b]
        matches = [body for body in arrows
                   if max(abs(u-v) for u,v in zip(box,body["bbox"]))<=2]
        if len(matches)!=1:
            continue
        contact = raw_voltage_body_contact(rgb,matches[0])
        if not contact or math.dist(contact["point"],(pin["point"]["x"],origin-pin["point"]["y"]))>2:
            continue
        view = _inline_view(rgb,matches[0])
        if view is not None:
            plans.append((ref,value))
            views.extend([view,cv2.resize(view,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_NEAREST)])
    if not plans or len(plans)>32:
        return output,[]
    readings = recognize(views)
    if len(readings)!=len(views):
        return output,[]
    changes = []
    for (ref,value),a,b in zip(plans,readings[::2],readings[1::2]):
        if all(read["text"].strip().upper()=="+"+value and read["score"]>=.98 for read in (a,b)):
            changes.append({"component":ref,"before":value,"after":"+"+value})
    if not changes:
        return output,[]
    result = copy.deepcopy(output)
    for change in changes:
        result["components"][change["component"]]["value"] = change["after"]
    return result,changes
