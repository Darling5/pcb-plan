"""Remove image-proven diode body strokes, with local and partition guards."""
import copy
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph
from .led_geometry import visible_led_body
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import build_graph, project


def _groups(perception, settings):
    doc, _ = build_graph(perception, **settings)
    return [frozenset(parse_hypergraph(net['hyperGraph'], doc['components']))
            for net in doc['nets'].values()
            if parse_hypergraph(net['hyperGraph'], doc['components'])]


def _overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def remove_owned_diode_body_strokes(perception, rgb, topology_settings):
    """Return a copy; never infer polarity or connectivity from component names."""
    result = copy.deepcopy(perception)
    report = {'committed': [], 'rejected': [], 'removed': []}
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    pins = [(cid, key, [p['point']['x'], p['point']['y']])
            for cid, group in perception['pins'].items() for key, p in group.items()]
    for cid, component in perception['components'].items():
        group = perception['pins'].get(cid, {})
        if component['type'] != 'd' or set(group) != {'pin_1', 'pin_2'}:
            continue
        if [group[key].get('pinname') for key in ('pin_1', 'pin_2')] != ['K', 'A']:
            continue
        points = [[group[key]['point']['x'], group[key]['point']['y']] for key in ('pin_1', 'pin_2')]
        padding = max(12, math.ceil(math.dist(*points)/2))
        crop = [min(p[0] for p in points)-padding, min(p[1] for p in points)-padding,
                max(p[0] for p in points)+padding+1, max(p[1] for p in points)+padding+1]
        model = visible_led_body(rgb, crop, allow_terminal_hooks=True)
        if model is None:
            continue
        box = model['body_bbox']
        centre = [(component['bbox'][i]+component['bbox'][i+2])/2 for i in (0, 1)]
        tips = [model['pins'][key]['point'] for key in ('pin_1', 'pin_2')]
        if (max(math.dist(a, b) for a, b in zip(points, tips)) > 3
                or not box[0] <= centre[0] <= box[2] or not box[1] <= centre[1] <= box[3]
                or any(_overlap(box, other['bbox']) for owner, other in perception['components'].items() if owner != cid)):
            report['rejected'].append({'component': cid, 'reason': 'ambiguous_body_or_polarity'})
            continue
        primitives = [(kind, i, seg) for kind in ('wires', 'connectors')
                      for i, seg in enumerate(result.get(kind, []))]
        matches = [(kind, i, seg) for kind, i, seg in primitives
                   if min(max(math.dist(seg[0], points[0]), math.dist(seg[1], points[1])),
                          max(math.dist(seg[1], points[0]), math.dist(seg[0], points[1]))) <= 2]
        if len(matches) != 1:
            report['rejected'].append({'component': cid, 'reason': 'non_unique_body_primitive'})
            continue
        kind, index, segment = matches[0]
        midpoint = [(segment[0][i]+segment[1][i])/2 for i in (0, 1)]
        if (math.dist(*segment) < 6 or not box[0] < midpoint[0] < box[2]
                or not box[1] < midpoint[1] < box[3]
                or any(owner != cid and project(point, segment)[0] <= 3 for owner, _, point in pins)
                or any(project(j['point'], segment)[0] <= 2
                       and min(math.dist(j['point'], p) for p in points) > 3
                       for j in perception.get('junctions', []))):
            report['rejected'].append({'component': cid, 'reason': 'body_pin_or_junction_interference'})
            continue
        interferes = False
        for other_kind, other_index, seg in primitives:
            if (other_kind, other_index) == (kind, index):
                continue
            # Conservative enclosing-box guard also covers diagonal crossings.
            bounds = [min(p[0] for p in seg)-1, min(p[1] for p in seg)-1,
                      max(p[0] for p in seg)+1, max(p[1] for p in seg)+1]
            if _overlap(box, bounds):
                interferes = True
                break
        continuations = []
        for point, opposite in ((points[0], points[1]), (points[1], points[0])):
            found = []
            for other_kind, other_index, seg in primitives:
                if (other_kind, other_index) == (kind, index):
                    continue
                for near, far in (seg, seg[::-1]):
                    if (math.dist(near, point) <= 2 and math.dist(near, far) >= 6
                            and sum((far[i]-point[i])*(point[i]-opposite[i]) for i in (0, 1)) > 0
                            and colour_support(red, green, seg)['green_support'] is not None
                            and colour_support(red, green, seg)['green_support'] >= .5
                            and raw_colour_connected(red, green, seg)):
                        found.append((other_kind, other_index))
            continuations.append(found)
        if interferes or not all(len(found) == 1 for found in continuations):
            report['rejected'].append({'component': cid, 'reason': 'missing_unique_outward_wires_or_body_crossing'})
            continue
        before = _groups(result, topology_settings)
        refs = {cid+'.1', cid+'.2'}
        targets = [g for g in before if refs <= g]
        if len(targets) != 1:
            continue
        trial = copy.deepcopy(result)
        del trial[kind][index]
        after = _groups(trial, topology_settings)
        target = targets[0]
        inside = [g for g in after if g & target]
        safe = (len(inside) == 2 and frozenset().union(*inside) == target
                and all(g <= target and not refs <= g for g in inside)
                and Counter(g for g in before if g != target) == Counter(g for g in after if not g & target)
                and all(any(g <= old for old in before) for g in after))
        if not safe:
            report['rejected'].append({'component': cid, 'reason': 'partition_guard'})
            continue
        result = trial
        report['committed'].append(cid)
        report['removed'].append({'component': cid, 'kind': kind, 'segment': segment,
                                  'body_bbox': box, 'member_groups': [sorted(g) for g in inside]})
    return result, report
