"""Review isolated box pins with a visible neutral terminal marker, not GT."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph, split_ref
from .power import _red_mask


def _terminal_marker_candidates(rgb, point, box, neutral_threshold=220):
    x, y = point
    a, b, c, d = box
    directions = [direction for condition, direction in (
        (x < a and b <= y <= d, (-1, 0)),
        (x > c and b <= y <= d, (1, 0)),
        (y < b and a <= x <= c, (0, -1)),
        (y > d and a <= x <= c, (0, 1))) if condition]
    if len(directions) != 1:
        return []
    dx, dy = directions[0]
    px, py = round(x), round(y)
    height, width = rgb.shape[:2]
    if not 22 <= px < width - 22 or not 22 <= py < height - 22:
        return []
    pixels = np.asarray(rgb[py - 22:py + 23, px - 22:px + 23]).astype(np.int16)
    red = _red_mask(pixels)
    green = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25)
    if green[14:31, 14:31].any():
        return []
    neutral = (pixels.max(axis=2) < neutral_threshold) & (pixels.max(axis=2) - pixels.min(axis=2) < 35)
    contours, _ = cv2.findContours(neutral.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        bx, by, bw, bh = cv2.boundingRect(contour)
        cx, cy = bx + (bw - 1) / 2, by + (bh - 1) / 2
        if not (3 <= bw <= 9 and 3 <= bh <= 9 and max(bw, bh) <= 1.8 * min(bw, bh)
                and 5 <= cv2.contourArea(contour) <= 50 and math.hypot(cx - 22, cy - 22) <= 4):
            continue
        inward = []
        outward = []
        for offset in range(7, 19):
            ix, iy = round(cx - dx * offset), round(cy - dy * offset)
            ox, oy = round(cx + dx * offset), round(cy + dy * offset)
            inward.append(bool(red[iy - 1:iy + 2, ix - 1:ix + 2].any()))
            patch = pixels[oy - 1:oy + 2, ox - 1:ox + 2]
            outward.append(bool((patch.min(axis=2) < 210).any()))
        if sum(inward) >= 10 and not any(outward):
            candidates.append(dict(point=[px - 22 + cx, py - 22 + cy],
                                   bbox=[px-22+bx, py-22+by, px-22+bx+bw, py-22+by+bh],
                                   contour_area=float(cv2.contourArea(contour))))
    return candidates


def terminal_marker(rgb, point, box):
    candidates = _terminal_marker_candidates(rgb, point, box)
    return candidates[0]['point'] if len(candidates) == 1 else None


def prune_marked_terminal_singletons(output, rgb, y_origin):
    result = copy.deepcopy(output)
    refs = {nid: parse_hypergraph(net.get("hyperGraph"), output["components"])
            for nid, net in output["nets"].items()}
    memberships = Counter(ref for group in refs.values() for ref in group)
    removed = []
    for nid, net in output["nets"].items():
        group = refs[nid]
        if len(group) != 1 or net.get("edges") != {} or memberships[group[0]] != 1:
            continue
        resolved = split_ref(group[0], output["components"])
        if resolved is None:
            continue
        cid, number = resolved
        component = output["components"][cid]
        pin = output.get("pins", {}).get(cid, {}).get("pin_" + number)
        if component.get("type") != "box" or pin is None:
            continue
        box = component["bbox"]
        marker = terminal_marker(rgb, [pin["point"]["x"], y_origin - pin["point"]["y"]],
                                 [box[0], y_origin - box[3], box[2], y_origin - box[1]])
        if marker is not None:
            del result["nets"][nid]
            removed.append({"net": nid, "pin": group[0], "marker": marker})
    return result, {"nets_removed": len(removed), "removed": removed}


def withdraw_marked_terminal_members(output, rgb, y_origin, *, junctions=None, max_changes=4):
    """Withdraw one uniquely owned open terminal, never its pin or any wire."""
    from .direct_contact_review import body_end
    from .short_wire_review import colour_support, raw_colour_connected
    from .topology import project

    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 16:
        raise ValueError('Open terminal withdrawal budget must be an integer in [0,16]')
    result = copy.deepcopy(output)
    report = {'withdrawn': []}
    if junctions is None or max_changes == 0:
        return result, report
    components = output['components']
    members = {nid: parse_hypergraph(net['hyperGraph'], components) for nid, net in output['nets'].items()}
    counts = Counter(ref for group in members.values() for ref in group)
    points = {cid+'.'+key.removeprefix('pin_'): [pin['point']['x'], y_origin-pin['point']['y']]
              for cid, group in output['pins'].items() for key, pin in group.items()}
    boxes = {cid: [c['bbox'][0], y_origin-c['bbox'][3], c['bbox'][2], y_origin-c['bbox'][1]]
             for cid, c in components.items()}
    edges = [[[p['x'], y_origin-p['y']] for p in edge]
             for net in output['nets'].values() for edge in net['edges'].values()]
    nodes = [list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']]
             for j in junctions]
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    neutral = (pixels.max(axis=2) < 220) & (pixels.max(axis=2)-pixels.min(axis=2) < 35)
    blank = np.zeros_like(red)
    plans = []
    for nid, refs in members.items():
        if len(refs) < 2 or not output['nets'][nid]['edges']:
            continue
        for ref in refs:
            resolved = split_ref(ref, components)
            if resolved is None or counts[ref] != 1 or ref not in points:
                continue
            cid, _ = resolved
            if components[cid]['type'] != 'box':
                continue
            point = points[ref]
            marker = terminal_marker(rgb, point, boxes[cid])
            face = body_end(point, boxes[cid])
            if marker is None or face is None or math.dist(marker, point) > 2:
                continue
            lead = [face, marker]
            support = colour_support(red, blank, lead)
            if (support['red_support'] is None or support['red_support'] < .5
                    or not raw_colour_connected(red, neutral, lead)):
                continue
            if any(other != ref and project(location, lead)[0] <= 3 for other, location in points.items()):
                continue
            if any(project(node, lead)[0] <= 3 for node in nodes):
                continue
            if any(any(project(sample, edge)[0] <= 3 for sample in np.linspace(*lead, math.ceil(math.dist(*lead))+1))
                   for edge in edges):
                continue
            lo = [min(p[i] for p in lead)-2 for i in range(2)]
            hi = [max(p[i] for p in lead)+2 for i in range(2)]
            if any(other != cid and min(box[2], hi[0]) >= max(box[0], lo[0])
                   and min(box[3], hi[1]) >= max(box[1], lo[1]) for other, box in boxes.items()):
                continue
            plans.append({'net': nid, 'pin': ref, 'marker': marker, 'body_face': list(face)})
    if len(plans) > max_changes:
        return result, report
    for nid, refs in members.items():
        accepted = [p for p in plans if p['net'] == nid]
        withdrawn = {p['pin'] for p in accepted}
        kept = [ref for ref in refs if ref not in withdrawn]
        if accepted and kept:
            result['nets'][nid]['hyperGraph'] = '('+','.join(kept)+')'
            report['withdrawn'].extend(accepted)
    return result, report


def _prune_marked_singletons(output, rgb, y_origin, component_types, *, single_pin=False):
    """Fit an observed grey terminal without extending its output pin."""
    from .short_wire_review import raw_colour_connected
    from .topology import project

    result=copy.deepcopy(output)
    members={nid:parse_hypergraph(n.get('hyperGraph'),output['components']) for nid,n in output['nets'].items()}
    counts=Counter(ref for refs in members.values() for ref in refs)
    red=_red_mask(rgb)
    pixels=rgb.astype(np.int16)
    neutral=(pixels.max(axis=2)<220)&(pixels.max(axis=2)-pixels.min(axis=2)<35)
    points={(cid,key.removeprefix('pin_')):[p['point']['x'],y_origin-p['point']['y']]
            for cid,group in output['pins'].items() for key,p in group.items()}
    removed=[]
    for nid,net in output['nets'].items():
        refs=members[nid]
        if len(refs)!=1 or net.get('edges')!={} or counts[refs[0]]!=1:
            continue
        resolved=split_ref(refs[0],output['components'])
        if resolved is None:
            continue
        cid,number=resolved
        component=output['components'][cid]
        if component.get('type') not in component_types:
            continue
        if single_pin and len(output.get('pins', {}).get(cid, {})) != 1:
            continue
        pin=output.get('pins',{}).get(cid,{}).get('pin_'+number)
        if pin is None:
            continue
        b=component['bbox'];box=[b[0],y_origin-b[3],b[2],y_origin-b[1]]
        x,y=pin['point']['x'],y_origin-pin['point']['y']
        a,b,c,d=box
        options=[(direction,face) for condition,direction,face in (
            (x<a and b<=y<=d,(-1,0),[a,y]),(x>c and b<=y<=d,(1,0),[c,y]),
            (y<b and a<=x<=c,(0,-1),[x,b]),(y>d and a<=x<=c,(0,1),[x,d])) if condition]
        if len(options)!=1:
            continue
        (dx,dy),face=options[0]
        px,py=round(x),round(y)
        if not 22<=px<rgb.shape[1]-22 or not 22<=py<rgb.shape[0]-22:
            continue
        contours,_=cv2.findContours(neutral[py-22:py+23,px-22:px+23].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        candidates=[]
        for contour in contours:
            xx,yy,w,h=cv2.boundingRect(contour)
            if not 3<=w<=9 or not 3<=h<=9:
                continue
            centre=[px-22+xx+(w-1)/2,py-22+yy+(h-1)/2]
            across=abs((centre[0]-x)*dy-(centre[1]-y)*dx)
            if across>2 or (centre[0]-face[0])*dx+(centre[1]-face[1])*dy<=0:
                continue
            marker=terminal_marker(rgb,centre,box)
            if marker is None or not raw_colour_connected(red,neutral,[face,marker]):
                continue
            if any(key!=(cid,number) and project(point,[face,marker])[0]<=2 for key,point in points.items()):
                continue
            if not any(math.dist(marker,other)<=1 for other in candidates):
                candidates.append(marker)
        if len(candidates)==1:
            del result['nets'][nid]
            removed.append({'net':nid,'pin':refs[0],'marker':candidates[0],'point_unchanged':[x,y]})
    return result,{'nets_removed':len(removed),'removed':removed}


def prune_marked_port_singletons(output, rgb, y_origin):
    """Fit a port's observed grey terminal, without extending its output pin."""
    return _prune_marked_singletons(output, rgb, y_origin, {'net_input', 'net_output'})


def prune_marked_power_singletons(output, rgb, y_origin):
    """Remove empty records for visibly open, single-pin power terminals.

    A grey marker, continuous inward red lead and absent outward continuation
    are required. Components, pins, coordinates and physical wires survive.
    """
    return _prune_marked_singletons(output, rgb, y_origin, {'gnd', 'v'}, single_pin=True)
