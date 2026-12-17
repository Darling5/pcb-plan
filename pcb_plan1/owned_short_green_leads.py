"""Experimental pre-graph recovery of observed short IC-to-unowned-body wires."""
import copy
import math
from collections import defaultdict

import numpy as np

from .axial_symbol_evidence import inventory_axial_symbols
from .direct_contact_review import body_end
from .green_wire_layer import green_wire_mask
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project, segment_hits


def recover_short_green_leads(perception, rgb, *, max_length=32, max_new=16):
    if (type(max_length) not in (int, float) or not math.isfinite(max_length) or not 3 < max_length <= 64
            or type(max_new) is not int or not 0 <= max_new <= 64):
        raise ValueError('Invalid short green lead budget or length')
    report = dict(added=[], rejected={}, budget_exceeded=False)
    result = copy.deepcopy(perception)
    if not max_new:
        return result, report
    inventory = inventory_axial_symbols(rgb, allow_color_transition=True)
    if inventory['budget_exceeded']:
        report['budget_exceeded'] = True
        return result, report
    boxes = {cid: c['bbox'] for cid, c in perception['components'].items()}
    models = [m for m in inventory['candidates'] if not any(
        min(m['measured_body_bbox'][2], b[2]) > max(m['measured_body_bbox'][0], b[0])
        and min(m['measured_body_bbox'][3], b[3]) > max(m['measured_body_bbox'][1], b[1])
        for b in boxes.values())]
    red = _red_mask(rgb)
    green, _ = green_wire_mask(rgb)
    blank = np.zeros_like(green)
    pins = {(cid, key): [p['point']['x'], p['point']['y']]
            for cid, group in perception['pins'].items() for key, p in group.items()}
    slots = {cid: lead_slots(dict(bbox=boxes[cid]), red, require_complete=True)
             for cid, c in perception['components'].items() if c['type'] == 'box'}
    existing = [*perception.get('wires', []), *perception.get('connectors', [])]
    plans = defaultdict(list)
    for ref, point in pins.items():
        cid, key = ref
        if cid not in slots:
            continue
        name = perception['pins'][cid][key].get('pinname', '')
        if not name or name.upper().replace(' ', '') in {'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
            continue
        matched = [s for s in slots[cid] if math.dist(s['point'], point) <= 2]
        if len(matched) != 1 or sum(math.dist(q, point) <= 3 for q in pins.values()) != 1:
            continue
        face = body_end(point, boxes[cid])
        if face is None or not raw_colour_connected(red, blank, [face, point]):
            continue
        for model in models:
            for target in model['green_contacts']:
                length = math.dist(point, target)
                if not 3 <= length < max_length:
                    continue
                dx, dy = point[0]-face[0], point[1]-face[1]
                norm = math.hypot(dx, dy)
                if norm < 4:
                    continue
                forward = dx*(target[0]-point[0])+dy*(target[1]-point[1])
                across = abs(dx*(target[1]-point[1])-dy*(target[0]-point[0]))/norm
                if forward <= 0 or across > 1:
                    continue
                line = [list(point), list(target)]
                samples = np.linspace(*line, math.ceil(length)+1)
                if any(other != cid and any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
                                            for p in samples) for other, b in boxes.items()):
                    continue
                endpoint_red = np.zeros_like(red)
                x, y = map(round, point)
                endpoint_red[max(0, y-1):y+2, max(0, x-1):x+2] = red[max(0, y-1):y+2, max(0, x-1):x+2]
                if (not raw_colour_connected(endpoint_red, green, line)
                        or colour_support(blank, green, line)['green_support'] < .8):
                    continue
                if any(other != ref and project(q, line)[0] <= 3 for other, q in pins.items()):
                    continue
                if any(segment_hits(line, edge) or min(project(p, edge)[0] for p in line) <= 2
                       for edge in existing):
                    continue
                if any(project(j['point'], line)[0] <= 2 for j in perception.get('junctions', [])):
                    continue
                plans[ref].append(dict(pin=list(ref), segment=line,
                                       unowned_body_bbox=model['measured_body_bbox']))
    accepted = [rows[0] for rows in plans.values() if len(rows) == 1]
    accepted = [p for p in accepted if not any(q is not p and segment_hits(p['segment'], q['segment'])
                                              for q in accepted)]
    if len(accepted) > max_new:
        report['budget_exceeded'] = True
        return result, report
    for plan in accepted:
        result.setdefault('wire_pin_owners', []).append(dict(wire_index=len(result['wires']),
            component=plan['pin'][0], pin_number=plan['pin'][1].removeprefix('pin_')))
        result['wires'].append(copy.deepcopy(plan['segment']))
    report['added'] = accepted
    return result, report
