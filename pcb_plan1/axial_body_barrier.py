"""Experimental image-owned axial diode body isolation, with partition guards."""
import copy
from collections import Counter

import numpy as np
import cv2

from .axial_symbol_evidence import measure_axial_symbol, subtract_measured_body
from .edarace_bridge import parse_hypergraph
from .topology import build_graph


def isolate_axial_bodies(perception, rgb, topology_settings, *, transition_components=()):
    if not isinstance(transition_components, (tuple, list, set, frozenset)) or not all(isinstance(cid, str) for cid in transition_components):
        raise ValueError('Explicit transition component identities required')
    transition_components = set(transition_components)
    result = copy.deepcopy(perception)
    report = {'proposed': [], 'committed': [], 'rejected': [], 'changes': []}
    models = []
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    for cid, component in perception['components'].items():
        pins = perception['pins'].get(cid, {})
        if component['type'] != 'd' or len(pins) != 2:
            continue
        model = measure_axial_symbol(rgb, component['bbox'], allow_color_transition=cid in transition_components)
        if model is None:
            continue
        box, axis = model['measured_body_bbox'], model['axis']
        points = sorted(([p['point']['x'], p['point']['y']] for p in pins.values()), key=lambda p: p[axis])
        if (points[0][axis] >= box[axis] or points[1][axis] <= box[axis+2] or
                any(abs(p[1-axis]-model['green_contacts'][0][1-axis]) > 3 for p in points)):
            report['rejected'].append({'component': cid, 'reason': 'pins_do_not_straddle_body'})
            continue
        if any(min(box[2], other['bbox'][2]) > max(box[0], other['bbox'][0]) and
               min(box[3], other['bbox'][3]) > max(box[1], other['bbox'][1])
               for owner, other in perception['components'].items() if owner != cid):
            report['rejected'].append({'component': cid, 'reason': 'other_body_overlap'})
            continue
        if green[box[1]:box[3], box[0]:box[2]].any():
            report['rejected'].append({'component': cid, 'reason': 'green_wire_in_body'})
            continue
        foreign_pin = any(box[0]-3 <= pin['point']['x'] <= box[2]+3 and
                          box[1]-3 <= pin['point']['y'] <= box[3]+3
                          for owner, group in perception['pins'].items() if owner != cid
                          for pin in group.values())
        junction = any(box[0]-2 <= j['point'][0] <= box[2]+2 and
                       box[1]-2 <= j['point'][1] <= box[3]+2 for j in perception.get('junctions', []))
        rect = (box[0], box[1], box[2]-box[0], box[3]-box[1])
        crossing = any(subtract_measured_body(segment, model) == [segment] and
                       cv2.clipLine(rect, tuple(map(round, segment[0])), tuple(map(round, segment[1])))[0]
                       for kind in ('wires', 'connectors') for segment in perception.get(kind, []))
        if foreign_pin or junction or crossing:
            report['rejected'].append({'component': cid, 'reason': 'body_interference'})
            continue
        models.append((cid, model))
    uses = Counter(tuple(model['red_bbox']) for _, model in models)
    for cid, model in models:
        if uses[tuple(model['red_bbox'])] != 1:
            report['rejected'].append({'component': cid, 'reason': 'shared_red_component'})
            continue
        changes = []
        for kind in ('wires', 'connectors'):
            updated = []
            for segment in result.get(kind, []):
                pieces = subtract_measured_body(segment, model)
                if pieces != [segment]:
                    changes.append({'component': cid, 'kind': kind, 'before': segment, 'after': pieces})
                updated.extend(pieces)
            result[kind] = updated
        if changes:
            report['proposed'].append({'component': cid, 'model': model})
            report['changes'].extend(changes)
    if not report['changes']:
        return copy.deepcopy(perception), report
    def groups(document):
        return [frozenset(parse_hypergraph(n['hyperGraph'], document['components']))
                for n in document['nets'].values() if parse_hypergraph(n['hyperGraph'], document['components'])]
    before, _ = build_graph(perception, **topology_settings)
    after, _ = build_graph(result, **topology_settings)
    old, new = groups(before), groups(after)
    all_refs = lambda values: frozenset().union(*values)
    safe = all_refs(old) == all_refs(new) and all(any(group <= previous for previous in old) for group in new)
    for row in report['proposed']:
        cid = row['component']
        own = {cid+'.'+str(key).removeprefix('pin_') for key in perception['pins'][cid]}
        safe = safe and len(own) == 2 and not any(own <= group for group in new)
    if not safe:
        report['rejected'].append({'reason': 'partition_guard'})
        return copy.deepcopy(perception), report
    report['committed'] = [row['component'] for row in report['proposed']]
    return result, report
