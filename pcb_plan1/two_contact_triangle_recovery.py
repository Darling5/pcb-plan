"""Read visible pin IDs for already identified two-contact triangular symbols."""
from collections import Counter
import math
import re

import cv2

from .closed_connector_recovery import _views
from .pin_bank_numbers import numbers_with_shared_orientation
from .triangle_enclosures import find_triangle_enclosures, measure_triangle_model
from .triangle_multilead_geometry import measure_triangle_contacts, number_patches


def recover_two_contact_triangle_pins(detections, rgb, ocr):
    proposals = []
    for enclosure in find_triangle_enclosures(rgb):
        geometry = measure_triangle_contacts(
            rgb, enclosure, allow_two_contacts=True, allow_blue_no_connect=True)
        if (geometry is None or len(geometry['contacts']) != 2 or
                {contact['side'] for contact in geometry['contacts']} != {'left', 'right'}):
            continue
        marked = any(contact.get('no_connect') for contact in geometry['contacts'])
        outline = measure_triangle_model(rgb, enclosure, outline_only=marked)
        if outline is None:
            continue
        bounds = outline['outline_bbox']
        owners = [
            index for index, item in enumerate(detections)
            if item['type'] == 'box' and
            max(abs(a-b) for a, b in zip(item.get('output_bbox') or item['bbox'], bounds)) <= 2
        ]
        if not owners and marked:
            proposals.append((None, geometry, bounds))
            continue
        if len(owners) != 1:
            continue
        index = owners[0]
        item = detections[index]
        if (item.get('pins') or not item.get('name') or
                not re.fullmatch(r'U\d+[A-Z]', item.get('designator') or '')):
            continue
        proposals.append((index, geometry, bounds))

    if len(proposals) > 16:
        return detections, {'added': [], 'budget_exceeded': True}
    claims = Counter(index for index, _, _ in proposals)
    identities = Counter(item.get('designator') for item in detections)
    result = list(detections)
    added = []
    new_items = []
    for index, geometry, bounds in proposals:
        item = (_read_new_unit(rgb, bounds, detections, ocr)
                if index is None else detections[index])
        if item is None or (index is not None and
                (claims[index] != 1 or identities[item['designator']] != 1)):
            continue
        try:
            patches = number_patches(rgb, geometry)
        except ValueError:
            continue
        readings = ocr.recognize_symbol_views([
            view for patch in patches for view in _views(patch['patch'], (0, 1, 2, 3))
        ])
        if len(readings) != 16:
            return detections, {'added': [], 'invalid_ocr_count': True}
        numbers = numbers_with_shared_orientation([readings[:8], readings[8:]])
        if None in numbers or len(set(numbers)) != 2:
            continue
        pins = [dict(number=number, name=number, point=patch['contact']['point'])
                for number, patch in zip(numbers, patches)]
        change = {'reference': item['designator'], 'numbers': numbers,
                  'marked_leads': [
                      {'number': number, 'point': patch['contact']['point'],
                       'body_x': bounds[0 if patch['contact']['side'] == 'left' else 2]}
                      for number, patch in zip(numbers, patches) if patch['contact'].get('no_connect')
                  ]}
        if index is None:
            new_items.append((dict(item, pins=pins), change))
        else:
            result[index] = dict(item, pins=pins)
            added.append(change)
    new_claims = Counter(item['designator'] for item, _ in new_items)
    for item, change in new_items:
        if new_claims[item['designator']] == 1:
            result.append(item)
            added.append(change)
    return result, {'added': added}


def clear_marked_triangle_lead_edges(output, recovery, identity_map, y_origin):
    """Keep the isolated terminal and remove edges confined to its symbol lead."""
    from .edarace_bridge import edges_to_lines, parse_hypergraph

    members = {key: parse_hypergraph(net['hyperGraph']) for key, net in output['nets'].items()}
    memberships = Counter(ref for refs in members.values() for ref in refs)
    singletons = {refs[0]: key for key, refs in members.items() if len(refs) == 1}
    removed = []
    for change in recovery['added']:
        ref = identity_map.get(change['reference'], change['reference'])
        for lead in change['marked_leads']:
            terminal = f"{ref}.{lead['number']}"
            if memberships[terminal] != 1 or terminal not in singletons:
                continue
            net = output['nets'][singletons[terminal]]
            segments = edges_to_lines(net['edges'])
            if not segments or len(segments) != len(net['edges']):
                continue
            x, y = lead['point']
            low, high = sorted((x, lead['body_x']))
            points = [point for segment in segments for point in segment]
            if (all(low-2 <= px <= high+2 and abs(py-(y_origin-y)) <= 2 for px, py in points)
                    and any(math.dist((px, py), (x, y_origin-y)) <= 2 for px, py in points)):
                removed.append({'terminal': terminal, 'edges_removed': len(segments)})
                net['edges'] = {}
    return removed


def _read_new_unit(rgb, bounds, detections, ocr):
    a, b, c, d = bounds
    if any(min(c, item['bbox'][2])-max(a, item['bbox'][0]) > 2 and
           min(d, item['bbox'][3])-max(b, item['bbox'][1]) > 2 for item in detections):
        return None
    left, right = max(0, math.floor(a)-16), min(rgb.shape[1], math.ceil(c)+16)
    top, bottom = max(0, math.floor(b)-64), math.floor(b)
    patch = rgb[top:bottom, left:right]
    if patch.shape[0] < 8:
        return None
    readings = []
    for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
        view = ocr._read(cv2.resize(patch, None, fx=3, fy=3, interpolation=mode))
        readings.append([word for word in view if word.get('score', 0) >= .9 and
                         a <= left+(word['bbox'][0]+word['bbox'][2])/6 <= c])
    references = [[word for word in view if re.fullmatch(r'U\d+[A-Z]', word['text'])]
                  for view in readings]
    if any(len(view) != 1 for view in references):
        return None
    first, second = references[0][0], references[1][0]
    ref = first['text']
    if ref != second['text'] or any(item.get('designator') == ref for item in detections):
        return None
    models = {item['name'] for item in detections if item.get('name') and
              re.fullmatch(re.escape(ref[:-1])+r'[A-Z]', item.get('designator') or '')}
    if len(models) != 1:
        return None
    model = next(iter(models))
    if any(sum(word['text'] == model for word in view) != 1 for view in readings):
        return None
    x1, y1, x2, y2 = first['bbox']
    return dict(designator=ref, type='box', name=model, value=None, bbox=list(bounds),
                centre=[(a+c)/2, (b+d)/2], orientation='box', score=first['score'],
                text_anchor=dict(first, bbox=[left+x1/3, top+y1/3, left+x2/3, top+y2/3]))
