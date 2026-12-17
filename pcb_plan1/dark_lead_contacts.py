"""Refine censored-by-color IC contacts, without changing wires or membership."""
import copy
import math
from collections import Counter

import numpy as np

from .colour_role_wires import colour_masks, _owned_ic_boundary
from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .green_wire_layer import observed_red_cores
from .isolated_pin_review import no_connect_cross
from .partial_pin_review import pin_side
from .pin_refinement import measure_box_lead_tip
from .short_wire_review import raw_colour_connected
from .topology import project


def refine_dark_lead_contacts(output, rgb, origin, *, junctions=()):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if origin != rgb.shape[0]:
        return result, report
    masks = colour_masks(rgb)
    red, green, _ = masks
    pixels = rgb.astype(np.int16)
    dark = (pixels[:, :, 0] > pixels[:, :, 1]+25) & (pixels[:, :, 0] > pixels[:, :, 2]+20) & (pixels[:, :, 0] > 60)
    ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(2)-pixels.min(2) > 25)
    blank = np.zeros_like(red)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    cores = observed_red_cores(rgb, [box for cid, box in boxes.items() if output['components'][cid]['type'] == 'box'])
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    members = {nid: parse_hypergraph(net['hyperGraph'], output['components']) for nid, net in output['nets'].items()}
    counts = Counter(ref for refs in members.values() for ref in refs)
    lines = [(nid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for edge in net['edges'].values()]
    plans = []
    for nid, refs in members.items():
        for ref in refs:
            resolved = split_ref(ref, output['components'])
            if resolved is None or ref not in points or counts[ref] != 1:
                continue
            cid, number = resolved
            if output['components'][cid]['type'] != 'box' or boxes[cid] not in cores:
                continue
            old = points[ref]
            if _owned_ic_boundary(output, nid, old, ink, origin, masks) != ref:
                continue
            box = boxes[cid]
            side = pin_side(old, box)
            if side is None:
                continue
            vertical = side in {'top', 'bottom'}
            b = [box[1], box[0], box[3], box[2]] if vertical else box
            p = {'x': old[1] if vertical else old[0], 'y': old[0] if vertical else old[1]}
            s = ('left' if side == 'top' else 'right') if vertical else side
            baseline = measure_box_lead_tip(red.T if vertical else red, b, p, s)
            measured = measure_box_lead_tip(dark.T if vertical else dark, b, p, s)
            if not baseline.get('usable_observed_endpoint') or not measured.get('usable_observed_endpoint'):
                continue
            current, new = baseline['candidate_point'], measured['candidate_point']
            if vertical:
                current, new = current[::-1], new[::-1]
            distance = math.dist(old, new)
            axis = 1 if vertical else 0
            direction = -1 if side in {'left', 'top'} else 1
            if (math.dist(old, current) > 2 or not 3 <= distance <= 12
                    or abs(new[1-axis]-old[1-axis]) > 1
                    or (new[axis]-old[axis])*direction <= 0):
                continue
            face = body_end(old, box)
            if (face is None or not raw_colour_connected(ink, blank, [face, new])
                    or no_connect_cross(rgb, new, reject_ambiguous=True) is not None):
                continue
            x, y = map(round, new)
            outlets = [[float(xx), float(yy)] for yy in range(max(0, y-4), min(rgb.shape[0], y+5))
                       for xx in range(max(0, x-4), min(rgb.shape[1], x+5)) if green[yy, xx]]
            if not any(raw_colour_connected(ink, blank, [new, q]) for q in outlets):
                continue
            if (any(other != ref and project(p, [old, new])[0] <= 2 for other, p in points.items())
                    or any(project(j['point'], [old, new])[0] <= 2 for j in junctions)
                    or any(owner != cid and min(old[0], new[0]) <= b[2] and max(old[0], new[0]) >= b[0]
                           and min(old[1], new[1]) <= b[3] and max(old[1], new[1]) >= b[1]
                           for owner, b in boxes.items())):
                report['rejected'].append({'pin': ref, 'reason': 'contact_interference'})
                continue
            if any((project(old, line)[0] <= 2 and project(new, line)[0] > 2)
                   or (owner != nid and project(new, line)[0] <= 2) for owner, line in lines):
                report['rejected'].append({'pin': ref, 'reason': 'existing_wire_contact_guard'})
                continue
            plans.append({'component': cid, 'number': number, 'net': nid, 'before': old, 'after': new,
                          'baseline_measurement': baseline, 'dark_measurement': measured})
    if len(plans) > 4:
        report['rejected'].append({'reason': 'change_budget'})
        return result, report
    for plan in plans:
        if any(other is not plan and math.dist(other['after'], plan['after']) <= 3 for other in plans):
            report['rejected'].append({'pin': plan['component']+'.'+plan['number'], 'reason': 'competing_proposals'})
            continue
        x, y = plan['after']
        result['pins'][plan['component']]['pin_'+plan['number']]['point'] = {'x': x, 'y': origin-y}
        report['changes'].append(plan)
    return result, report
