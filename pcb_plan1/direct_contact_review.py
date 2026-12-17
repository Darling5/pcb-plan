"""Image-supported direct IC/power and verified rectangular-resistor/GND contacts."""
import copy
import math
from collections import defaultdict

import numpy as np
import cv2

from .edarace_bridge import parse_hypergraph, split_ref
from .power import _red_mask
from .topology import project


def body_end(point, box):
    x, y = point
    a, b, c, d = box
    ends = [end for condition, end in (
        (x < a and b <= y <= d, (a, y)),
        (x > c and b <= y <= d, (c, y)),
        (y < b and a <= x <= c, (x, b)),
        (y > d and a <= x <= c, (x, d))) if condition]
    if len(ends) != 1:
        return None
    end = ends[0]
    distance = math.dist(point, end)
    if not 6 <= distance <= 60:
        return None
    return end


def red_lead_to_body(red, point, box):
    end = body_end(point, box)
    if end is None:
        return False
    x, y = point
    distance = math.dist(point, end)
    hits = []
    for xx, yy in zip(np.linspace(x, end[0], math.ceil(distance) + 1),
                      np.linspace(y, end[1], math.ceil(distance) + 1)):
        px, py = round(xx), round(yy)
        if not 1 <= px < red.shape[1] - 1 or not 1 <= py < red.shape[0] - 1:
            return False
        hits.append(bool(red[py - 1:py + 2, px - 1:px + 2].any()))
    return all(hits)


def connected_red_contact(red, point, box, target_point, target_box):
    first, last = body_end(point, box), body_end(target_point, target_box)
    if first is None or last is None:
        return False
    nodes = [first, point, target_point, last]
    left = math.floor(min(p[0] for p in nodes)) - 2
    top = math.floor(min(p[1] for p in nodes)) - 2
    right = math.ceil(max(p[0] for p in nodes)) + 3
    bottom = math.ceil(max(p[1] for p in nodes)) + 3
    if left < 0 or top < 0 or right > red.shape[1] or bottom > red.shape[0]:
        return False
    corridor = np.zeros((bottom - top, right - left), dtype=np.uint8)
    local = [(round(x - left), round(y - top)) for x, y in nodes]
    for start, end in zip(local, local[1:]):
        cv2.line(corridor, start, end, 1, thickness=3)
    # Restrict the search corridor, but never close or dilate the actual red ink.
    _, labels = cv2.connectedComponents((red[top:bottom, left:right] & (corridor > 0)).astype(np.uint8),
                                       connectivity=8)
    shared = None
    for x, y in local:
        found = set(np.unique(labels[y - 1:y + 2, x - 1:x + 2])) - {0}
        shared = found if shared is None else shared & found
    return len(shared) == 1


def _rectangular_body_supported(red, box):
    a, b, c, d = box
    left, top = max(0, math.floor(a)-4), max(0, math.floor(b)-4)
    right, bottom = min(red.shape[1], math.ceil(c)+4), min(red.shape[0], math.ceil(d)+4)
    contours, hierarchy = cv2.findContours(red[top:bottom, left:right].astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    choices = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] < 0:
            continue
        polygon = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True)
        x, y, w, h = cv2.boundingRect(contour)
        if len(polygon) != 4 or min(w, h) < 6 or not 1.5 <= max(w, h)/min(w, h) <= 8:
            continue
        corners = [(x, y), (x+w-1, y), (x, y+h-1), (x+w-1, y+h-1)]
        if (cv2.contourArea(contour) < .75*(w-1)*(h-1)
                or any(min(math.dist(p[0], q) for q in corners) > 2 for p in polygon)):
            continue
        inner = [x+left, y+top, x+left+w, y+top+h]
        if max(abs(u-v) for u, v in zip(inner, box)) <= 3:
            choices.append(inner)
    return len(choices) == 1


def join_direct_power_contacts(output, rgb, y_origin, *, source_type='box', junctions=None, max_changes=8):
    """The optional resistor mode requires current nodes and a bounded batch."""
    if source_type not in {'box', 'r'}:
        raise ValueError('Direct contacts support box or rectangular resistor sources')
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Direct contact budget must be an integer in [0,32]')
    if source_type == 'r' and (junctions is None or max_changes == 0):
        return copy.deepcopy(output), {'joins': [], 'nets_joined': 0}
    result = copy.deepcopy(output)
    red = _red_mask(rgb)
    components = output["components"]
    members = {nid: parse_hypergraph(net.get("hyperGraph"), components)
               for nid, net in output["nets"].items()}
    owners = defaultdict(set)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].add(nid)
    points, anchors = {}, []
    for cid, group in output.get("pins", {}).items():
        for key, pin in group.items():
            ref = cid + "." + key.removeprefix("pin_")
            point = (pin["point"]["x"], pin["point"]["y"])
            points[ref] = point
            if components[cid].get("type") in {"gnd", "v"} and len(owners[ref]) == 1:
                anchors.append((ref, cid, point, next(iter(owners[ref]))))

    def image_box(cid):
        a, b, c, d = components[cid]["bbox"]
        return a, y_origin - d, c, y_origin - b

    ground_models = []
    nodes = []
    if source_type == 'r':
        from .ground_geometry import augment_ground_symbols
        ground_models = augment_ground_symbols(rgb, [])
        nodes = [list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']] for j in junctions]

    proposals = []
    for source, refs in members.items():
        if len(refs) != 1 or output["nets"][source].get("edges") != {}:
            continue
        ref = refs[0]
        resolved = split_ref(ref, components)
        if resolved is None or ref not in points or len(owners[ref]) != 1:
            continue
        cid, _ = resolved
        if components[cid].get("type") != source_type:
            continue
        if source_type == 'r' and (len(output['pins'][cid]) != 2 or not _rectangular_body_supported(red, image_box(cid))):
            continue
        if source_type == 'r':
            a, b, c, d = image_box(cid)
            if any(other != cid and min(c, image_box(other)[2]) > max(a, image_box(other)[0])
                   and min(d, image_box(other)[3]) > max(b, image_box(other)[1]) for other in components):
                continue
        point = points[ref]
        close = [anchor for anchor in anchors if anchor[3] != source and math.dist(point, anchor[2]) <= 2]
        if len(close) != 1:
            continue
        target_ref, target_cid, target_point, target = close[0]
        if source_type == 'r':
            from .symbol_ownership import enclosure_evidence
            if components[target_cid]['type'] != 'gnd':
                continue
            if enclosure_evidence(rgb, image_box(target_cid)):
                continue
            target_image = [target_point[0], y_origin-target_point[1]]
            matches = [model for model in ground_models
                       if max(abs(a-b) for a, b in zip(image_box(target_cid), model.get('output_bbox', model['bbox']))) <= 3
                       and math.dist(target_image, model['power_tip']) <= 1]
            if len(matches) != 1:
                continue
        if any(other not in {ref, target_ref} and math.dist(point, location) <= 2
               for other, location in points.items()):
            continue
        competing = False
        for nid, net in output["nets"].items():
            if nid in {source, target}:
                continue
            for edge in net.get("edges", {}).values():
                segment = tuple((p["x"], p["y"]) for p in edge)
                if project(point, segment)[0] <= 2:
                    competing = True
                    break
            if competing:
                break
        if competing:
            continue
        image_point = (point[0], y_origin - point[1])
        target_image_point = (target_point[0], y_origin - target_point[1])
        if (not red_lead_to_body(red, image_point, image_box(cid)) or
                not red_lead_to_body(red, target_image_point, image_box(target_cid))):
            continue
        if not connected_red_contact(red, image_point, image_box(cid),
                                     target_image_point, image_box(target_cid)):
            continue
        if source_type == 'r':
            from .short_wire_review import raw_colour_connected
            from .topology import segment_hits
            first, last = body_end(image_point, image_box(cid)), body_end(target_image_point, image_box(target_cid))
            extent = [first, last]
            distance = math.dist(first, image_point)
            axis = 0 if abs(image_point[0]-first[0]) > abs(image_point[1]-first[1]) else 1
            # Right/bottom bounds are exclusive; anchor behind the actual wall.
            inward = 2 if image_point[axis] > first[axis] else 1
            inside = [first[i]-inward*(image_point[i]-first[i])/distance for i in range(2)]
            if not raw_colour_connected(red, np.zeros_like(red), [inside, last]):
                continue
            if any(other not in {ref, target_ref} and project([p[0], y_origin-p[1]], extent)[0] <= 2 for other, p in points.items()):
                continue
            if any(project(p, extent)[0] <= 2 for p in nodes):
                continue
            if any(segment_hits(extent, [[p['x'], y_origin-p['y']] for p in edge])
                   or any(project([p['x'], y_origin-p['y']], extent)[0] <= 2 for p in edge)
                   for net in output['nets'].values() for edge in net['edges'].values()):
                continue
        proposals.append({"source_net": source, "target_net": target, "pin": ref,
                          "target_pin": target_ref, "point": list(image_point),
                          "target_point": list(target_image_point), "distance": math.dist(point, target_point)})
    if source_type == 'r' and len(proposals) > max_changes:
        return result, {'joins': [], 'nets_joined': 0}
    for proposal in proposals:
        target = result["nets"][proposal["target_net"]]
        refs = parse_hypergraph(target["hyperGraph"], components)
        target["hyperGraph"] = "(" + ",".join([*refs, proposal["pin"]]) + ")"
        del result["nets"][proposal["source_net"]]
    return result, {"joins": proposals, "nets_joined": len(proposals)}
