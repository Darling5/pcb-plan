"""Recover repeated numeric terminals using an observed orientation anchor."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .green_wire_layer import observed_red_cores
from .partial_pin_review import lead_slots, pin_side
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def repeated_glyphs(rgb, box, slot):
    if slot['side'] not in {'top', 'bottom'}:
        return None
    x, y = slot['point']
    edge = box[1] if slot['side'] == 'top' else box[3]
    if abs(y-edge) < 12:
        return None
    height, width = rgb.shape[:2]
    left, right = max(0, math.floor(x)-24), min(width, math.ceil(x)+24)
    top, bottom = max(0, math.floor(edge)-24), min(height, math.ceil(edge)+24)
    pixels = rgb[top:bottom, left:right].astype(np.int16)
    black = (pixels.max(2) < 200) & (pixels.max(2)-pixels.min(2) < 45)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(black.astype('uint8'), 8)
    choices = [[], []]
    for index, (a, b, w, h, area) in enumerate(stats[1:], 1):
        if (area < 8 or w < 5 or h < 3 or not .5 <= w/h <= 3
                or a == 0 or b == 0 or a+w == black.shape[1] or b+h == black.shape[0]):
            continue
        gx, gy = left+a, top+b
        if not x-20 <= gx+w/2 <= x+8:
            continue
        if gy+h <= edge-2:
            side = 0
        elif gy >= edge+2:
            side = 1
        else:
            continue
        mask = labels[b:b+h, a:a+w] == index
        glyph = np.full((h, w, 3), 255, dtype=np.uint8)
        glyph[mask] = 0
        choices[side].append({'bounds': [int(gx), int(gy), int(gx+w), int(gy+h)], 'glyph': glyph})
    return [group[0] for group in choices] if all(len(group) == 1 for group in choices) else None


def anchored_orientation(observations):
    def token(pair):
        if len(pair) != 2 or any(not isinstance(r.get('text'), str) or
                                 not isinstance(r.get('score'), (float, int)) or
                                 isinstance(r['score'], bool) or not math.isfinite(r['score']) or
                                 not .99 <= r['score'] <= 1 for r in pair):
            return None
        a, b = (r['text'].strip() for r in pair)
        return a if a == b and a.isascii() and a.isdigit() and 1 <= len(a) <= 3 else None

    proposals = []
    for cid in sorted({r['component'] for r in observations}):
        rows = [r for r in observations if r['component'] == cid]
        anchors = [r for r in rows if len(r['anchors']) == 1]
        if not anchors:
            continue
        choices = [turn for turn in ('1', '3') if all(
            token(r['rotation_readings'][turn]) == r['anchors'][0].removeprefix('pin_') for r in anchors)]
        if len(choices) != 1:
            continue
        turn = choices[0]
        for row in rows:
            number = token(row['rotation_readings'][turn])
            if not row['anchors'] and number is not None:
                proposals.append(dict(component=cid, slot=row['slot'], number=number,
                                      rotation=turn, anchor_slots=[r['slot'] for r in anchors],
                                      electrical_repair_authorized=False))
    return proposals


def recover_repeated_terminal_numbers(output, rgb, origin, reader, *, junctions=()):
    result = copy.deepcopy(output)
    report = {'observations': [], 'added': [], 'rejected': [], 'views': 0}
    if origin != rgb.shape[0] or not callable(reader):
        return result, report
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items() if c['type'] == 'box'}
    cores = observed_red_cores(rgb, list(boxes.values()))
    red = _red_mask(rgb)
    black_green = np.zeros_like(red)
    views, observations = [], []
    for cid, box in boxes.items():
        if box not in cores:
            continue
        group = output['pins'].get(cid, {})
        for slot in lead_slots({'bbox': box}, red, require_complete=True):
            pair = repeated_glyphs(rgb, box, slot)
            if pair is None:
                continue
            anchors = []
            for key, pin in group.items():
                point = [pin['point']['x'], origin-pin['point']['y']]
                if (pin_side(point, box) == slot['side'] and abs(point[0]-slot['point'][0]) <= 3
                        and math.dist(point, slot['point']) <= 8):
                    anchors.append(key)
            observations.append(dict(component=cid, slot=slot, anchors=anchors,
                                     glyph_bounds=[g['bounds'] for g in pair]))
            for turn in (1, 3):
                for glyph in pair:
                    view = np.ascontiguousarray(np.rot90(glyph['glyph'], turn))
                    view = cv2.copyMakeBorder(view, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    views.append(cv2.resize(view, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    if len(views) > 64:
        report['rejected'].append({'reason': 'view_budget'})
        return result, report
    if not views:
        return result, report
    try:
        readings = reader(views)
        if not isinstance(readings, list) or len(readings) != len(views):
            raise ValueError('Recognition length mismatch')
        for i, row in enumerate(observations):
            row['rotation_readings'] = {str(turn): readings[4*i+2*j:4*i+2*j+2] for j, turn in enumerate((1, 3))}
        proposals = anchored_orientation(observations)
    except (ValueError, TypeError, KeyError, AttributeError):
        report['rejected'].append({'reason': 'invalid_readings'})
        return result, report
    report['observations'], report['views'] = observations, len(views)
    counts = Counter((p['component'], p['number']) for p in proposals)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    for proposal in proposals:
        cid, number, slot = proposal['component'], proposal['number'], proposal['slot']
        key = 'pin_'+number
        point = slot['point']
        box = boxes[cid]
        body_point = [point[0], box[1] if slot['side'] == 'top' else box[3]]
        if (key in output['pins'].get(cid, {}) or counts[(cid, number)] != 1
                or not raw_colour_connected(red, black_green, [point, body_point])
                or any(math.dist(point, [p['point']['x'], origin-p['point']['y']]) <= 3
                       for group in output['pins'].values() for p in group.values())
                or any(project(j['point'], [point, body_point])[0] <= 2 for j in junctions)):
            report['rejected'].append({'component': cid, 'number': number, 'reason': 'identity_or_lead_interference'})
            continue
        overlapping = False
        for owner, component in output['components'].items():
            if owner == cid:
                continue
            a, b, c, d = component['bbox']
            other = [a, origin-d, c, origin-b]
            if (min(point[1], body_point[1]) <= other[3] and max(point[1], body_point[1]) >= other[1]
                    and other[0]-2 <= point[0] <= other[2]+2):
                overlapping = True
        targets = set()
        # A red/green raster junction can contain dark mixed-color pixels.
        # Admit only observed pixels next to this contact, never white gaps.
        junction_red = red.copy()
        x, y = map(round, point)
        left, right = max(0, x-2), min(rgb.shape[1], x+3)
        top, bottom = max(0, y-2), min(rgb.shape[0], y+3)
        patch = pixels[top:bottom, left:right]
        mixed = ((patch[:, :, 0] > patch[:, :, 2]+20) &
                 (patch[:, :, 1] > patch[:, :, 2]+20) &
                 (np.maximum(patch[:, :, 0], patch[:, :, 1]) < 200) &
                 (np.abs(patch[:, :, 0]-patch[:, :, 1]) < 60))
        junction_red[top:bottom, left:right] |= mixed
        for nid, net in output['nets'].items():
            for edge in net['edges'].values():
                seg = [[p['x'], origin-p['y']] for p in edge]
                if project(point, seg)[0] > 2:
                    continue
                # Require real green at the existing contact, not an inferred red bridge.
                near = min(seg, key=lambda p: math.dist(p, point))
                far = max(seg, key=lambda p: math.dist(p, point))
                if math.dist(near, point) > 2 or math.dist(near, far) < 6:
                    overlapping = True
                    continue
                length = math.dist(near, far)
                sample = [near, [near[i]+(far[i]-near[i])*min(1, 6/length) for i in (0, 1)]]
                if (colour_support(red, green, sample)['green_support'] >= .8
                        and raw_colour_connected(junction_red, green, [point, sample[1]])):
                    targets.add(nid)
                else:
                    overlapping = True
        if overlapping or len(targets) != 1:
            report['rejected'].append({'component': cid, 'number': number, 'reason': 'non_unique_real_wire_contact'})
            continue
        nid = next(iter(targets))
        members = parse_hypergraph(result['nets'][nid]['hyperGraph'], output['components'])
        ref = cid+'.'+number
        if any(ref in parse_hypergraph(n['hyperGraph'], output['components']) for n in output['nets'].values()):
            continue
        result['pins'].setdefault(cid, {})[key] = {'pinname': number, 'point': {'x': point[0], 'y': origin-point[1]}}
        result['nets'][nid]['hyperGraph'] = '('+','.join(members+[ref])+')'
        report['added'].append(dict(component=cid, number=number, net=nid, point=point, rotation=proposal['rotation']))
    return result, report
