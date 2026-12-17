"""Recover printed power pins of a recognized split-symbol package."""
from collections import Counter
import math
import re

import cv2
import numpy as np

from .lead_owned_words import word_views
from .pin_bank_numbers import agreed_number, number_views
from .power import _red_mask
from .segment import _rectangle_red_coverage
from .visible_ic_pins import _horizontal_leads


def _read_rotated_pins(image, box, recognize):
    red = _red_mask(image)
    if _rectangle_red_coverage(red, box) < .95:
        return None
    a, b, c, d = box
    if any(_horizontal_leads(red.T, [b, a, d, c], side) for side in ('left', 'right')):
        return None
    midpoint = (a+c)//2
    pins = []
    for side, edge, direction in (('left', a, -1), ('right', c, 1)):
        slots = _horizontal_leads(red, box, side, require_complete=True)
        if len(slots) != 1:
            return None
        x, y = slots[0]
        start, end = sorted((round(x), edge+4*direction))
        numeral = number_views(image, {'pitch': min(32, c-a)},
                               {'a': start, 'b': end, 'start': (x, y)})
        lo, hi = (a+5, midpoint) if direction == -1 else (midpoint, c-5)
        word = word_views(image, [lo, round(y)-24, hi, round(y)+24])
        if numeral is None or word is None:
            return None
        reads = recognize(numeral['views']+word['views'])
        if len(reads) != 4:
            return None
        number = agreed_number(reads[:2])
        names = {r['text'] for r in reads[2:] if r['score'] >= .9}
        if (number is None or len(names) != 1 or
                any(r['score'] < .9 for r in reads[2:])):
            return None
        pins.append({'number': number, 'name': names.pop(), 'point': [x, y]})
    names = {pin['name'] for pin in pins}
    if len({pin['number'] for pin in pins}) != 2 or not any(
            names == {'GND', supply} for supply in ('VCC', 'VDD', 'VBAT', 'VSS')):
        return None
    return pins


def _follow_near_green_dot(rgb, point, direction):
    x, y = map(round, point)
    if not 5 <= x < rgb.shape[1]-5 or not 13 <= y < rgb.shape[0]-13:
        return None
    pixels = rgb[y-13:y+14, x-5:x+6].astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    if not any(green[13+direction*step, 4:7].any() for step in (1, 2, 3)):
        return None
    radii = cv2.distanceTransform(green.astype(np.uint8), cv2.DIST_L2, 5)
    candidates = []
    for step in range(1, 9):
        row = 13+direction*step
        support = green[row, 4:7].any()
        if not support and step > 2:
            break
        for col in range(4, 7):
            if radii[row, col] >= 3:
                candidates.append((float(radii[row, col]), col, row))
    if not candidates:
        return list(point)
    radius = max(value for value, _, _ in candidates)
    centres = [(col, row) for value, col, row in candidates if value == radius]
    return [float(x-5+np.mean([col for col, _ in centres])),
            float(y-13+np.mean([row for _, row in centres]))]


def recover_split_power_pins(detections, rgb, triangle_review, recognize):
    """Complete a two-terminal sibling only after both names and IDs agree."""
    recognized = {change['reference'] for change in triangle_review['added']}
    identities = Counter(item.get('designator') for item in detections)
    siblings = {item['designator']: item.get('name') for item in detections
                if item.get('designator') in recognized}
    result = list(detections)
    changes = []
    for index, item in enumerate(detections):
        ref, model = item.get('designator') or '', item.get('name')
        if (ref in recognized or item['type'] != 'box' or not model or identities[ref] != 1 or
                not re.fullmatch(r'U\d+[A-Z]', ref) or
                sum(sibling[:-1] == ref[:-1] and name == model for sibling, name in siblings.items()) < 2 or
                len(item.get('pins', ())) > 1):
            continue
        a, b, c, d = map(round, item['bbox'])
        if not (30 <= c-a <= 160 and 30 <= d-b <= 160 and
                12 <= a < c <= rgb.shape[1]-12 and 62 <= b < d <= rgb.shape[0]-62):
            continue
        image = rgb[b-62:d+62, a-12:c+12]
        for clockwise in (True, False):
            height, width = image.shape[:2]
            rot = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE)
            box = [61, 12, height-63, width-12] if clockwise else [62, 11, height-62, width-13]
            pins = _read_rotated_pins(rot, box, recognize)
            if pins is None:
                continue
            for pin in pins:
                x, y = pin['point']
                point = [a-12+y, d+61-x] if clockwise else [c+11-y, b-62+x]
                pin['point'] = _follow_near_green_dot(rgb, point, -1 if point[1] < b else 1)
                if pin['point'] is not None and math.dist(point, pin['point']) > 2:
                    pin['junction'] = True
            if any(pin['point'] is None for pin in pins):
                continue
            if any(not any(old['number'] == pin['number'] and old['name'] == pin['name'] and
                           math.dist(old['point'], pin['point']) <= 10 for pin in pins)
                   for old in item.get('pins', ())):
                continue
            result[index] = dict(item, pins=pins)
            changes.append({'reference': ref, 'pins': pins})
            break
    return result, changes


def preserve_split_power_junctions(output, changes, identity_map, y_origin):
    """Restore measured junction coordinates when supported by the final net."""
    from .edarace_bridge import edges_to_lines, parse_hypergraph

    members = {key: parse_hypergraph(net['hyperGraph']) for key, net in output['nets'].items()}
    restored = []
    for change in changes:
        ref = identity_map.get(change['reference'], change['reference'])
        for observed in change['pins']:
            if not observed.get('junction'):
                continue
            number = observed['number']
            pin = output['pins'].get(ref, {}).get('pin_'+number)
            nets = [key for key, group in members.items() if f'{ref}.{number}' in group]
            if pin is None or pin['pinname'] != observed['name'] or len(nets) != 1:
                continue
            old = (pin['point']['x'], pin['point']['y'])
            x, y = observed['point']
            measured = (x, y_origin-y)
            if not 2 < math.dist(old, measured) <= 10:
                continue
            net = output['nets'][nets[0]]
            segments = {key: edges_to_lines({key: edge}) for key, edge in net['edges'].items()}
            if any(len(lines) != 1 for lines in segments.values()):
                continue
            degrees = Counter(point for lines in segments.values() for point in lines[0])
            nearby = [point for point in degrees if math.dist(point, measured) <= 2]
            if len(nearby) != 1 or degrees[nearby[0]] < 2:
                continue
            target = nearby[0]
            stems = [key for key, lines in segments.items() if set(lines[0]) == {old, target}]
            if degrees[old] and (degrees[old] != 1 or len(stems) != 1):
                continue
            if any(other is not pin and math.dist(old, (other['point']['x'], other['point']['y'])) <= 2
                   for group in output['pins'].values() for other in group.values()):
                continue
            pin['point'] = {'x': target[0], 'y': target[1]}
            for key in stems:
                del net['edges'][key]
            restored.append({'terminal': f'{ref}.{number}', 'point': list(target), 'removed': stems})
    return restored
