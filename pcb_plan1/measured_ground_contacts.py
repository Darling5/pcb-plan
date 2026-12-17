"""Measure three-bar ground stems; keep network membership unchanged."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .ground_geometry import _horizontal_ground_candidates
from .power import _red_mask
from .topology import project, segment_hits
from .triangle_ground import _stem_contact
from .short_wire_review import colour_support, raw_colour_connected
from .symbol_ownership import enclosure_evidence


def _observed_ground_transition(red,green,ink,base,outward,width,first):
    """A short colour blend is raw ink, never a missing-pixel allowance."""
    axis=0 if outward[0] else 1;cross=1-axis;half=math.ceil(width/2)
    narrow=0
    for step in range(first,65):
        q=[round(v) for v in base];q[axis]+=step*outward[axis]
        if not half+2<=q[0]<red.shape[1]-half-2 or not half+2<=q[1]<red.shape[0]-half-2:return None
        row=red[q[1],q[0]-half:q[0]+half+1] if axis==1 else red[q[1]-half:q[1]+half+1,q[0]]
        indices=np.flatnonzero(row)
        if len(indices):
            if (len(indices)>5 or np.any(np.diff(indices)>1)
                    or abs(float(np.median(indices))-half)>1.5):return None
            narrow+=1;continue
        if narrow<3:return None
        contact=None
        for offset in range(4):
            yy,xx=q[1]+offset*outward[1],q[0]+offset*outward[0]
            choices=[]
            for delta in (-1,0,1):
                p=[xx,yy];p[cross]+=delta
                if green[p[1],p[0]]:choices.append(p)
            if choices:
                contact=min(choices,key=lambda p:math.dist(p,[xx,yy]));break
        if contact is None:return None
        # Only this measured short red-to-green interface permits mixed colour.
        lo=min(q[axis],contact[axis])-1;hi=max(q[axis],contact[axis])+1
        bounds=[None,None]
        bounds[axis]=slice(lo,hi+1)
        bounds[cross]=slice(math.ceil(base[cross]-2),math.floor(base[cross]+2)+1)
        region=(bounds[1],bounds[0]);mixed=np.zeros_like(red)
        mixed[region]=ink[region]&~red[region]&~green[region]
        start=[round(v) for v in base];start[axis]+=first*outward[axis]
        end=[contact[i]+4*outward[i] for i in (0,1)]
        if not raw_colour_connected(red|mixed,green,[start,end]):return None
        return dict(contact=list(map(float,contact)),first_weak_pixel=q,
                    measured_transition_window=[lo,hi,float(base[cross]-2),float(base[cross]+2)])
    return None


def _ground_masks(rgb, red, margin=25):
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+margin) & (pixels[:, :, 1] > pixels[:, :, 2]+margin)
    ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+margin) & (pixels.max(axis=2)-pixels.min(axis=2) > margin)
    return red, green, ink


def ground_stem_contact(rgb, box, tip, axis, *, observed_transition=False):
    if type(observed_transition) is not bool:raise ValueError('Observed ground transition mode must be boolean')
    return _ground_stem_contact(_ground_masks(rgb, _red_mask(rgb)), box, tip, axis,
                                observed_transition=observed_transition)


def _ground_stem_contact(masks, box, tip, axis, *, observed_transition):
    red, green, ink = masks
    centre = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    outward = [0, 0]
    outward[axis] = 1 if tip[axis] > centre[axis] else -1
    # Existing three-bar models put their provisional tip 20px from the long bar.
    base = [tip[i]-20*outward[i] for i in range(2)]
    base[axis] = float(round(base[axis]))
    across = 1-axis
    width = box[2]-box[0] if axis == 1 else box[3]-box[1]
    centres, first = [], None
    for step in range(1, 10):
        q = [round(v) for v in base]
        q[axis] += outward[axis]*step
        if not 5 <= q[0] < red.shape[1]-5 or not 5 <= q[1] < red.shape[0]-5:
            return None
        lo = q[across]-4
        profile = red[q[1], lo:lo+9] if axis == 1 else red[lo:lo+9, q[0]]
        found = np.flatnonzero(profile)
        if 1 <= len(found) <= 5 and not np.any(np.diff(found) > 1) and found[0] > 0 and found[-1] < 8:
            centres.append(float(np.median(found)+lo))
            first = step if first is None else first
    if len(centres) < 3 or max(centres)-min(centres) > .5:
        return None
    base[across] = float(np.median(centres))
    contact = _stem_contact(red, green, base, outward, width)
    transition=None
    if contact is None and observed_transition:
        transition=_observed_ground_transition(red,green,ink,base,outward,width,first)
        if transition is not None:contact=transition['contact']
    if contact is None:
        return None
    length = (contact[axis]-round(base[axis]))*outward[axis]
    if not 5 <= length <= 60:
        return None
    # Require every axial slice, including the colour transition, to contain ink.
    # The original contact reader alone can seed green across a one-pixel gap.
    for step in range(first, math.ceil(length)+5):
        q = [round(v) for v in base]
        q[axis] += outward[axis]*step
        if not 2 <= q[0] < red.shape[1]-2 or not 2 <= q[1] < red.shape[0]-2:
            return None
        sl = (q[1], slice(q[0]-1, q[0]+2)) if axis == 1 else (slice(q[1]-1, q[1]+2), q[0])
        if not ink[sl].any() or (step >= length+1 and not green[sl].any()):
            return None
    start = [round(v) for v in base]
    stop = list(start)
    start[axis] += outward[axis]*first
    stop[axis] += outward[axis]*(math.ceil(length)+4)
    x1, y1 = min(start[0], stop[0])-1, min(start[1], stop[1])-1
    x2, y2 = max(start[0], stop[0])+2, max(start[1], stop[1])+2
    corridor = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
    a, b = (start[0]-x1, start[1]-y1), (stop[0]-x1, stop[1]-y1)
    cv2.line(corridor, a, b, 1, 1)
    corridor = cv2.dilate(corridor, np.ones((1, 3) if axis == 1 else (3, 1), dtype=np.uint8))
    _, labels = cv2.connectedComponents((ink[y1:y2, x1:x2] & (corridor > 0)).astype(np.uint8), connectivity=8)
    def labels_at(point):
        x, y = point
        profile = labels[y, max(0, x-1):x+2] if axis == 1 else labels[max(0, y-1):y+2, x]
        return set(map(int, np.unique(profile)))-{0}
    if len(labels_at(a) & labels_at(b)) != 1:
        return None
    return dict(contact=list(map(float, contact)), base=base, outward=outward, stem_centres=centres,
                **({'observed_transition_evidence':transition} if transition is not None else {}))


def _ground_models(red_mask, origin):
    red = red_mask.astype(np.uint8)*255
    models = [(b, t, 1) for b, t in _horizontal_ground_candidates(red)]
    rotated = cv2.rotate(red, cv2.ROTATE_90_CLOCKWISE)
    models.extend(([b[1], origin-b[2], b[3], origin-b[0]], [t[1], origin-t[0]], 0)
                  for b, t in _horizontal_ground_candidates(rotated))
    return models


def refine_measured_ground_contacts(output, rgb, origin, *, junctions=None, max_changes=8,
                                   trim_owned_stem_edges=False, observed_bar_contacts=False,
                                   isolated_only=False, weak_chroma_fallback=False):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Ground contact budget must be an integer in [0,32]')
    if not isinstance(trim_owned_stem_edges, bool):
        raise ValueError('Owned ground stem edge mode must be boolean')
    if type(observed_bar_contacts) is not bool or (observed_bar_contacts and not trim_owned_stem_edges):
        raise ValueError('Observed ground bar contacts require boolean mode and owned stem trimming')
    if type(isolated_only) is not bool or (isolated_only and trim_owned_stem_edges):
        raise ValueError('Isolated ground mode only changes pin coordinates')
    if type(weak_chroma_fallback) is not bool or (weak_chroma_fallback and not isolated_only):
        raise ValueError('Weak chroma fallback requires isolated ground mode')
    if junctions is None or origin != rgb.shape[0] or max_changes == 0:
        return result, report
    red_mask = _red_mask(rgb)
    models = _ground_models(red_mask, origin)
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]] for cid, c in components.items()}
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    owners = {}
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], components):
            owners.setdefault(ref, []).append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    nodes = [list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']] for j in junctions]
    plans, rejected = [], Counter()
    masks = None
    weak_models = weak_masks = None
    for cid, component in components.items():
        ref = cid+'.1'
        if component['type'] != 'gnd' or set(output['pins'].get(cid, {})) != {'pin_1'} or len(owners.get(ref, [])) != 1:
            continue
        if isolated_only:
            net = output['nets'][owners[ref][0]]
            if net['edges'] or parse_hypergraph(net['hyperGraph'], components) != [ref]:
                continue
        if observed_bar_contacts and str(output['pins'][cid]['pin_1'].get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:
            rejected['no_connect_ground_terminal']+=1;continue
        old = points[ref]
        # Raster rounding shifts the provisional tip independently on each
        # axis. A unique body and the measured stem still determine the output.
        choices = [(b, t, axis) for b, t, axis in models
                   if max(abs(x-y) for x, y in zip(boxes[cid], b)) <= 3
                   and (max(abs(x-y) for x, y in zip(old, t)) <= 3
                        if isolated_only else math.dist(old, t) <= 1)]
        if len(choices) > 1 or (not choices and not weak_chroma_fallback):
            continue
        if trim_owned_stem_edges and enclosure_evidence(rgb, boxes[cid]):
            rejected['unresolved_ground_enclosure'] += 1
            continue
        if choices and masks is None:
            masks = _ground_masks(rgb, red_mask)
        proof = (_ground_stem_contact(masks, *choices[0], observed_transition=observed_bar_contacts or isolated_only)
                 if choices else None)
        used_fallback = False
        if proof is None and weak_chroma_fallback:
            if weak_models is None:
                red, green, blue = np.moveaxis(rgb.astype(np.int16), 2, 0)
                weak_red = (red > green+15) & (red > blue+15) & (red > 90)
                weak_models = _ground_models(weak_red, origin)
                weak_masks = _ground_masks(rgb, weak_red, margin=15)
            weak_choices = [(b, t, axis) for b, t, axis in weak_models
                            if max(abs(x-y) for x, y in zip(boxes[cid], b)) <= 3
                            and max(abs(x-y) for x, y in zip(old, t)) <= 3]
            if len(weak_choices) == 1:
                proof = _ground_stem_contact(weak_masks, *weak_choices[0], observed_transition=True)
                used_fallback = proof is not None
        if proof is None:
            rejected['no_continuous_measured_stem'] += 1
            continue
        new = proof['contact']
        if isolated_only:
            if any(other != ref and math.dist(new, point) <= 2 for other, point in points.items()):
                rejected['near_existing_terminal'] += 1
                continue
            plans.append(dict(component=cid, pin=ref, before=list(old), after=new,
                              evidence=proof, weak_chroma=used_fallback))
            continue
        outward = proof['outward']
        pin_before = list(old)
        if trim_owned_stem_edges:
            attached = []
            for nid, eid, line in edges:
                if nid != owners[ref][0]:
                    continue
                for i, point in enumerate(line):
                    distance, t, _ = project(point, [proof['base'], new])
                    bx=boxes[cid]
                    in_owned_bar=(observed_bar_contacts and math.dist(point,proof['base'])<=3
                                  and bx[0]<=point[0]<=bx[2] and bx[1]<=point[1]<=bx[3])
                    if ((distance <= 2 and 0 <= t < 1) or in_owned_bar) and sum((new[k]-point[k])*outward[k] for k in range(2)) >= 3:
                        attached.append((nid, eid, i, line))
        else:
            if (sum((new[i]-old[i])*outward[i] for i in range(2)) < 3
                    or math.dist(old, new) > math.dist(proof['base'], new)):
                continue
            attached = [(nid, eid, i, line) for nid, eid, line in edges for i, point in enumerate(line) if math.dist(point, old) <= .1]
        if len(attached) != 1 or attached[0][0] != owners[ref][0]:
            rejected['not_unique_leaf_edge'] += 1
            continue
        nid, eid, end, line = attached[0]
        if trim_owned_stem_edges:
            old = line[end]
            _, green, ink = masks
            support = colour_support(red_mask, green, [old, new])
            if (support['red_support'] is None or support['red_support'] < .8
                    or not raw_colour_connected(ink, np.zeros_like(ink), [old, new])):
                rejected['unproven_removed_ground_stem'] += 1
                continue
        other = line[1-end]
        direction = [other[i]-new[i] for i in range(2)]
        if (math.dist(other, new) < 8 or sum(direction[i]*outward[i] for i in range(2)) <= 0
                or abs(direction[0]*outward[1]-direction[1]*outward[0]) > 2):
            continue
        removed = [old, new]
        if (any(r != ref and project(p, removed)[0] <= 2 for r, p in points.items())
                or any(project(p, removed)[0] <= 2 for p in nodes)
                or any((onid, oeid) != (nid, eid) and (segment_hits(removed, e) or any(project(p, removed)[0] <= 2 for p in e)) for onid, oeid, e in edges)
                or any(key != cid and any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in (old, new, proof['base'])) for key, b in boxes.items())):
            rejected['protected_contact_or_symbol'] += 1
            continue
        plans.append(dict(component=cid, pin=ref, net=nid, edge=eid, end=end, before=old, pin_before=pin_before, after=new, evidence=proof))
    if len(plans) > max_changes:
        report['rejected'] = {'budget_exceeded': len(plans)}
        return result, report
    if isolated_only:
        plans = [p for p in plans if not any(q is not p
                 and (p['weak_chroma'] or not q['weak_chroma'])
                 and math.dist(p['after'], q['after']) <= 2 for q in plans)]
    for plan in plans:
        point = {'x': plan['after'][0], 'y': origin-plan['after'][1]}
        result['pins'][plan['component']]['pin_1']['point'] = dict(point)
        if not isolated_only:
            result['nets'][plan['net']]['edges'][plan['edge']][plan['end']] = dict(point)
    report['changes'] = plans
    report['rejected'] = dict(rejected)
    return result, report
