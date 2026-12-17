"""Reject an unconnected passive whose literal is already owned by an IC model.

This narrow source observer requires a closed IC frame and an attached closed
triangle where the passive was guessed. It does not classify the triangle as
ground, invent a missing IC terminal, or change any connected network.
"""
import copy
import math
import cv2
import numpy as np
from .power import _red_mask
from .direct_ic_ground_lead_emission import _closed_source_frame
from .direct_contact_review import _rectangular_body_supported
from .passive_terminal_bend_wires import _one_raw_polyline
from .edarace_bridge import parse_hypergraph

def _name_values(component):
    return {component[key] for key in ('name', 'Name')
            if isinstance(component.get(key), str) and component[key]}

def _literal_name(component):
    values = _name_values(component)
    return next(iter(values)) if len(values) == 1 else None

def observe_model_reference_conflicts(o, rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] * rgb.shape[1] > 16000000:
        return []
    if len(o['components']) > 4096 or sum((len(g) for g in o['pins'].values())) > 8192:
        return []
    h, w = rgb.shape[:2]
    red = _red_mask(rgb)
    boxes = {cid: [c['bbox'][0], h - c['bbox'][3], c['bbox'][2], h - c['bbox'][1]] for cid, c in o['components'].items()}
    contours, tree = cv2.findContours(red.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    triangles = []
    if tree is None:
        return []
    for i, c in enumerate(contours):
        if tree[0][i][3] < 0:
            continue
        area = cv2.contourArea(c)
        poly = cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)
        if not 20 <= area <= 4000 or len(poly) != 3 or (not cv2.isContourConvex(poly)):
            continue
        a, b, ww, hh = cv2.boundingRect(c)
        if min(ww, hh) < 5 or max(ww, hh) > 100:
            continue
        triangles.append(dict(polygon=poly[:, 0, :].tolist(), bbox=[a, b, a + ww, b + hh]))
    _, labels = cv2.connectedComponents(red.astype(np.uint8), connectivity=8)
    proposals = []
    for cid, c in o['components'].items():
        if c['type'] != 'r' or len(o['pins'].get(cid, {})) != 2 or c.get('value') not in (None, ''):
            continue
        if _rectangular_body_supported(red, boxes[cid]):
            continue
        if len(_name_values(c)) > 1:
            continue
        # The bridge gives non-IC components their designator when name is
        # unset. Resolve that same literal before the export bridge runs.
        literal = _literal_name(c) or cid
        peers = [(host, cc) for host, cc in o['components'].items()
                 if cc['type'] == 'box' and literal
                 and len(_name_values(cc)) <= 1
                 and literal in {_literal_name(cc), cc.get('value')}]
        if len(peers) != 1:
            continue
        host, model = peers[0]
        host_box = boxes[host]
        if _closed_source_frame(red, host_box) is None:
            continue
        own_refs = {cid + '.' + k.removeprefix('pin_') for k in o['pins'][cid]}
        netrows = []
        bad = False
        for nid, n in o['nets'].items():
            refs = set(parse_hypergraph(n['hyperGraph'], o['components']))
            if refs & own_refs:
                if len(refs) != 1 or n['edges']:
                    bad = True
                    break
                netrows.append(nid)
        if bad or len(netrows) != 2:
            continue
        if any((sum((ref in parse_hypergraph(n['hyperGraph'], o['components']) for n in o['nets'].values())) != 1 for ref in own_refs)):
            continue
        a, b, d, e = boxes[cid]
        x, y = ((a + d) / 2, (b + e) / 2)
        near = []
        for tri in triangles:
            left, top, right, bottom = tri['bbox']
            cx = (left + right - 1) / 2
            if not left - 3 <= x <= right + 3 or not b - 3 <= top <= e + 3:
                continue
            pp = tri['polygon']
            pairs = [(pp[i], pp[(i + 1) % 3], pp[(i + 2) % 3]) for i in range(3) if abs(pp[i][1] - pp[(i + 1) % 3][1]) <= 2 and pp[(i + 2) % 3][1] > max(pp[i][1], pp[(i + 1) % 3][1]) + 4]
            if len(pairs) != 1:
                continue
            first, last, tip = pairs[0]
            base = [(first[0] + last[0]) / 2, (first[1] + last[1]) / 2]
            face = [base[0], host_box[3] - 1]
            if not host_box[0] + 4 < base[0] < host_box[2] - 4 or not 8 <= base[1] - face[1] <= 90:
                continue
            if not _one_raw_polyline(red, [face, base]):
                continue
            groups = []
            for xx, yy in (face, base):
                xx, yy = (round(xx), round(yy))
                groups.append(set(np.unique(labels[yy - 1:yy + 2, xx - 1:xx + 2])) - {0})
            common = set.intersection(*groups)
            if len(common) != 1:
                continue
            stem_ink = labels == next(iter(common))
            near.append(dict(triangle=tri, source_base=base, source_host_face=face, role='IC_model_literal_on_nonresistor_triangle', ground_classification_authorized=False))
        if len(near) == 1:
            proposals.append(dict(component=cid, host=host, nets=netrows, evidence=near[0]))
    return proposals

def withdraw_model_reference_conflicts(output, rgb, origin, *, max_changes=8):
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('Bounded model-reference conflict budget required')
    result = copy.deepcopy(output)
    report = dict(withdrawn=[], rejected=[], ground_components_added=0)
    if origin != rgb.shape[0] or max_changes == 0:
        return (result, report)
    plans = observe_model_reference_conflicts(output, rgb)
    if len(plans) > max_changes:
        return (result, dict(withdrawn=[], rejected=[dict(reason='change_budget')], ground_components_added=0))
    for plan in plans:
        del result['components'][plan['component']]
        del result['pins'][plan['component']]
        for net in plan['nets']:
            del result['nets'][net]
        report['withdrawn'].append(plan)
    return (result, report)
