"""Experimental color-body isolation independent of component name recognition."""
import copy

import cv2
import numpy as np

from .axial_symbol_evidence import inventory_axial_symbols, subtract_measured_body
from .edarace_bridge import parse_hypergraph
from .topology import build_graph


def isolate_unowned_bodies(perception, rgb, topology_settings):
    inventory = inventory_axial_symbols(rgb, allow_color_transition=True)
    report = dict(inventory=inventory, committed=[], rejected=[], changes=[])
    result = copy.deepcopy(perception)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    for model in inventory['candidates']:
        box = model['measured_body_bbox']
        if any(min(box[2], item['bbox'][2]) > max(box[0], item['bbox'][0]) and
               min(box[3], item['bbox'][3]) > max(box[1], item['bbox'][1])
               for item in perception['components'].values()):
            report['rejected'].append(dict(bbox=box, reason='existing_component_overlap'))
            continue
        foreign_pin = any(box[0]-3 <= pin['point']['x'] <= box[2]+3 and
                          box[1]-3 <= pin['point']['y'] <= box[3]+3
                          for group in perception['pins'].values() for pin in group.values())
        junction = any(box[0]-2 <= j['point'][0] <= box[2]+2 and
                       box[1]-2 <= j['point'][1] <= box[3]+2 for j in perception.get('junctions', []))
        rect = (box[0], box[1], box[2]-box[0], box[3]-box[1])
        crossing = any(subtract_measured_body(segment, model) == [segment] and
                       cv2.clipLine(rect, tuple(map(round, segment[0])), tuple(map(round, segment[1])))[0]
                       for kind in ('wires', 'connectors') for segment in perception.get(kind, []))
        if foreign_pin or junction or crossing or green[box[1]:box[3], box[0]:box[2]].any():
            report['rejected'].append(dict(bbox=box, reason='body_interference'))
            continue
        changed = False
        for kind in ('wires', 'connectors'):
            updated = []
            for segment in result.get(kind, []):
                pieces = subtract_measured_body(segment, model)
                if pieces != [segment]:
                    report['changes'].append(dict(bbox=box, kind=kind, before=segment, after=pieces))
                    changed = True
                updated.extend(pieces)
            result[kind] = updated
        if changed:
            report['committed'].append(model)
    if not report['changes']:
        return copy.deepcopy(perception), report

    def groups(document):
        return [frozenset(parse_hypergraph(net['hyperGraph'], document['components']))
                for net in document['nets'].values()
                if parse_hypergraph(net['hyperGraph'], document['components'])]

    before, _ = build_graph(perception, **topology_settings)
    after, _ = build_graph(result, **topology_settings)
    old, new = groups(before), groups(after)
    members = lambda values: frozenset().union(*values)
    if members(old) != members(new) or not all(any(group <= previous for previous in old) for group in new):
        report['rejected'].append(dict(reason='partition_guard'))
        report['committed'] = []
        return copy.deepcopy(perception), report
    return result, report
