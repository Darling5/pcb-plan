"""Atomic upstream geometry review and typed recovery in newly released regions."""
import copy
import math

import cv2
import numpy as np

from .owned_capacitor_recovery import label_views
from .power import _red_mask
from .same_side_resistor_values import _agreed, _scaled
from .segment import is_resistance_value
from .small_resistor_recovery import recover_small_owned_resistors
from .triangle_box_review import overlaps, refine_triangle_component_boxes


def contour_crosses_boxes(contour, boxes):
    """Use contour segments, not its enclosing rectangle, for released-region scope."""
    points = contour.reshape(-1, 2)
    for box in boxes:
        left, top = math.floor(box[0]), math.floor(box[1])
        right, bottom = math.ceil(box[2]), math.ceil(box[3])
        if right <= left or bottom <= top:
            continue
        rect = (left, top, right-left, bottom-top)
        for index, point in enumerate(points):
            following = points[(index+1) % len(points)]
            if cv2.clipLine(rect, tuple(map(int, point)), tuple(map(int, following)))[0]:
                return True
    return False


def unresolved_released_loops(rgb, old_boxes, detections):
    contours, hierarchy = cv2.findContours(_red_mask(rgb).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    if hierarchy is None:
        return result
    for i, contour in enumerate(contours):
        parent, depth = int(hierarchy[0][i][3]), 0
        while parent >= 0:
            depth += 1
            parent = int(hierarchy[0][parent][3])
        # RETR_TREE alternates foreground outlines and enclosed background holes.
        if depth % 2 != 1 or cv2.contourArea(contour) < 20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 6:
            continue
        box = [x, y, x+w, y+h]
        if not any(overlaps(box, old) for old in old_boxes):
            continue
        if not contour_crosses_boxes(contour, old_boxes):
            continue
        centre = [x+(w-1)/2, y+(h-1)/2]
        if not any(d['bbox'][0] <= centre[0] <= d['bbox'][2] and d['bbox'][1] <= centre[1] <= d['bbox'][3]
                   for d in detections):
            result.append(box)
    return result


def verify_resistor_fields(item, detections, texts, rgb, reader):
    anchor = item['text_anchor']['bbox']
    label = label_views(rgb, [math.floor(anchor[0])-2, math.floor(anchor[1])-2,
                             math.ceil(anchor[2])+2, math.ceil(anchor[3])+2])
    if label is None:
        return None
    readings = reader([_scaled(image, turn) for turn in range(4) for image in label['images']])
    if not isinstance(readings, list) or len(readings) != 8:
        return None
    turns = [turn for turn in range(4) if _agreed(readings[2*turn:2*turn+2], .98) == item['designator']]
    if len(turns) != 1:
        return None
    box = item['bbox']
    centre = [(box[i]+box[i+2])/2 for i in (0, 1)]
    label_centre = [(anchor[i]+anchor[i+2])/2 for i in (0, 1)]
    side = max(range(2), key=lambda i: abs(label_centre[i]-centre[i])/max(1, box[i+2]-box[i]))
    hints = []
    for text in texts:
        if _agreed([text, text], .98) is None or not is_resistance_value(text['text']):
            continue
        b = text['bbox']
        point = [(b[i]+b[i+2])/2 for i in (0, 1)]
        if ((point[side]-centre[side])*(label_centre[side]-centre[side]) >= 0 or
                abs(point[1-side]-label_centre[1-side]) > max(anchor[2]-anchor[0], anchor[3]-anchor[1])/2 or
                math.dist(point, centre) > 100):
            continue
        hints.append(text)
    if not hints or len({h['text'].strip() for h in hints}) != 1:
        return None
    first = [(hints[0]['bbox'][i]+hints[0]['bbox'][i+2])/2 for i in (0, 1)]
    if any(math.dist(first, [(h['bbox'][i]+h['bbox'][i+2])/2 for i in (0, 1)]) > 5 for h in hints):
        return None
    hint = max(hints, key=lambda h: h['score'])
    b = hint['bbox']
    value = label_views(rgb, [math.floor(b[0])-2, math.floor(b[1])-2, math.ceil(b[2])+2, math.ceil(b[3])+2])
    if value is None or any(overlaps(value['glyph_bounds'], d['bbox']) for d in detections):
        return None
    pair = reader([_scaled(image, turns[0]) for image in value['images']])
    word = _agreed(pair, .98) if isinstance(pair, list) else None
    if word != hint['text'].strip():
        return None
    return dict(value=word, reference_rotation=turns[0], glyph_bounds=value['glyph_bounds'], readings=pair)


def rescan_triangle_bodies(detections, texts, rgb, reader):
    report = {'geometry': None, 'added': [], 'proposed_additions': [], 'withheld': [], 'warnings': []}
    if len({d['designator'] for d in detections}) != len(detections):
        report['warnings'].append({'type': 'triangle_projection_duplicate_ids'})
        return list(detections), report
    origin = len(rgb)
    projection = {'components': {}, 'pins': {}, 'nets': {}}
    for item in detections:
        cid = item['designator']
        a, b, c, d = item.get('output_bbox') or item['bbox']
        projection['components'][cid] = {'type': item['type'], 'bbox': [a, origin-d, c, origin-b]}
        observed = [p['point'] for p in item.get('pins', [])]
        if item.get('power_tip') is not None:
            observed.append(item['power_tip'])
        if observed:
            projection['pins'][cid] = {'observed_'+str(i): {'point': {'x': p[0], 'y': origin-p[1]}}
                                       for i, p in enumerate(observed)}
    reviewed, geometry = refine_triangle_component_boxes(projection, rgb, origin, detections=detections, reader=reader)
    report['geometry'] = geometry
    report['warnings'].extend(geometry['warnings'])
    if not geometry['updates']:
        return list(detections), report
    by_id = {p['component']: p for p in geometry['updates']}
    result = []
    for old in detections:
        if old['designator'] not in by_id:
            result.append(old)
            continue
        item = copy.deepcopy(old)
        box = list(by_id[item['designator']]['model']['outline_bbox'])
        item.update(bbox=box, output_bbox=list(box), centre=[(box[i]+box[i+2])/2 for i in (0, 1)],
                    measured_triangle_body_evidence=copy.deepcopy(by_id[item['designator']]['model']))
        result.append(item)
    old_boxes = [p['before'] for p in geometry['updates']]
    candidates, recovery = recover_small_owned_resistors(result, texts, rgb, include_standard=True)
    report['resistor_models'] = recovery['model_count']
    for item in candidates[len(result):]:
        if not any(overlaps(item['bbox'], old) for old in old_boxes):
            continue
        try:
            fields = verify_resistor_fields(item, result, texts, rgb, reader)
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
            report['warnings'].append({'type': 'released_resistor_read_failed', 'error_type': type(error).__name__})
            fields = None
        if fields is None:
            report['withheld'].append({'component': item['designator'], 'reason': 'unconfirmed_resistor_fields'})
            continue
        item['value'] = fields['value']
        item['released_region_resistor_evidence'] = item.pop('small_owned_resistor_evidence')
        item['released_region_value_evidence'] = fields
        result.append(item)
        addition = {'component': item['designator'], 'bbox': item['bbox'], 'value': item['value'], 'pins': item['pins']}
        report['added'].append(copy.deepcopy(addition))
        report['proposed_additions'].append(copy.deepcopy(addition))
    unresolved = unresolved_released_loops(rgb, old_boxes, result)
    if unresolved:
        report['withheld'].append({'reason': 'unresolved_released_symbol', 'boxes': unresolved})
        report['added'] = []
        report['committed'] = False
        return list(detections), report
    report['committed'] = True
    return result, report
