"""Read-only raster evidence for two filled triangles meeting at a bar."""
from collections import Counter
import re

import cv2
import numpy as np

from .power import _red_mask
from .hollow_led_geometry import short_ink_transition


def observe_symmetric_diode_bodies(rgb):
    red = _red_mask(rgb)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    height, width = red.shape
    observed = []
    for identity, (x, y, w, h, _) in enumerate(stats[1:], 1):
        span, across = max(w, h), min(w, h)
        if not (12 <= across <= 70 and 3*across <= span <= min(300, 8*across)):
            continue
        if min(x, y) <= 2 or x+w >= width-2 or y+h >= height-2:
            continue
        vertical = bool(h >= w)
        mask = labels[y:y+h, x:x+w] == identity
        view = mask if vertical else mask.T
        profile = view.sum(axis=1, dtype=np.int32)
        wide = np.flatnonzero(profile >= .83*profile.max())
        bands = np.split(wide, np.flatnonzero(np.diff(wide) > 1)+1)
        if len(bands) != 3 or any(len(band) == 0 or len(band) > .25*across for band in bands):
            continue
        first, middle, last = bands
        a, b, c = (float(np.mean(band)) for band in bands)
        if min(b-a, c-b) < 5 or abs((b-a)-(c-b)) > .2*(c-a):
            continue
        left = profile[first[-1]+1:middle[0]]
        right = profile[middle[-1]+1:last[0]][::-1]
        if any(len(side) < 3 or side[0]-side[-1] < .15*across or
               np.mean(np.diff(side) <= 2) < .8 for side in (left, right)):
            continue
        stems = (view[:first[0]], view[last[-1]+1:])
        if any(len(stem) < .6*across or not (stem.sum(axis=1) <= 5).all() for stem in stems):
            continue
        axes = [float(np.median(np.nonzero(stem)[1])) for stem in stems]
        if abs(axes[0]-axes[1]) > 1.5 or abs(np.mean(axes)-(across-1)/2) > 2:
            continue
        axis = float(np.mean(axes))
        if vertical:
            body = [int(x), int(y+first[0]), int(x+w), int(y+last[-1]+1)]
            terminals = [[float(x+axis), float(y)], [float(x+axis), float(y+h-1)]]
        else:
            body = [int(x+first[0]), int(y), int(x+last[-1]+1), int(y+h)]
            terminals = [[float(x), float(y+axis)], [float(x+w-1), float(y+axis)]]
        observed.append({'bbox': body, 'stem_ends': terminals, 'vertical': vertical})
    return observed


def corroborate_stem_ends(rgb, observation):
    """Require continuous ink into a green conductor on both outward rays."""
    height, width = rgb.shape[:2]
    contacts = []
    for point, direction in zip(observation['stem_ends'], (-1, 1)):
        x, y = map(round, point)
        dx, dy = (0, direction) if observation['vertical'] else (direction, 0)
        for step in range(1, 4):
            samples = [(x+dx*i, y+dy*i) for i in (step, step+1)]
            if not all(0 <= px < width and 0 <= py < height for px, py in samples):
                continue
            if not all(g > r+25 and g > b+25
                       for r, g, b in (map(int, rgb[py, px]) for px, py in samples)):
                continue
            if short_ink_transition(rgb, [x, y], samples[0]):
                contacts.append({'red_end': list(point), 'first_green': list(samples[0])})
                break
        else:
            return None
    return contacts


def recover_numbered_symmetric_diodes(detections, rgb, ocr):
    from .closed_connector_recovery import _views
    from .pin_bank_numbers import numbers_with_shared_orientation
    from .split_power_pins import _follow_near_green_dot

    bodies = [body for body in observe_symmetric_diode_bodies(rgb) if body['vertical']]
    if len(bodies) > 24:
        return detections, {'added': [], 'reason': 'body_budget'}
    red = _red_mask(rgb)
    items = []
    for body in bodies:
        if corroborate_stem_ends(rgb, body) is None:
            continue
        a, b, c, d = body['bbox']
        width = c-a
        x = round(body['stem_ends'][0][0])
        y0, y1 = (round(point[1]) for point in body['stem_ends'])
        if a < 2*width or y0+3 >= b-2 or d+2 >= y1-2:
            continue
        references = []
        patch = rgb[b-4:d+4, a-2*width:a]
        for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            words = ocr._read(cv2.resize(patch, None, fx=3, fy=3, interpolation=mode))
            references.append([word for word in words if .9 <= word.get('score', 0) <= 1
                               and re.fullmatch(r'D\d+', word['text'])])
        if any(len(words) != 1 for words in references):
            continue
        first, second = references[0][0], references[1][0]
        ref = first['text']
        if ref != second['text']:
            continue
        views = []
        for top, bottom in ((y0+3, b-2), (d+2, y1-2)):
            glyph = np.where(red[top:bottom, x-width:x-2], 0, 255).astype(np.uint8)
            readings = ocr.recognize_symbol_views(
                _views(cv2.cvtColor(glyph, cv2.COLOR_GRAY2RGB), (0, 1, 2, 3)))
            if len(readings) != 8:
                return detections, {'added': [], 'reason': 'number_ocr_count'}
            views.append(readings)
        numbers = numbers_with_shared_orientation(views)
        if set(numbers) != {'1', '2'}:
            continue
        pins = [{'number': number, 'name': number,
                 'point': _follow_near_green_dot(rgb, point, direction) or point}
                for number, point, direction in zip(numbers, body['stem_ends'], (-1, 1))]
        u, v, w, z = first['bbox']
        anchor = dict(first, bbox=[a-2*width+u/3, b-4+v/3, a-2*width+w/3, b-4+z/3])
        items.append(dict(designator=ref, type='d', name=ref, value=None,
                          bbox=body['bbox'], centre=[(a+c)/2, (b+d)/2], orientation='v',
                          score=first['score'], text_anchor=anchor, pins=pins,
                          visible_passive_pins=True, symmetric_diode_observation=body))

    if not items:
        return detections, {'added': []}
    counts = Counter(item['designator'] for item in items)
    if any(count != 1 for count in counts.values()):
        return detections, {'added': [], 'reason': 'duplicate_readings'}
    replaced = []
    for index, old in enumerate(detections):
        a, b, c, d = old['bbox']
        centre = [(a+c)/2, (b+d)/2]
        footprints = []
        for item in items:
            left, top, right, bottom = item['bbox']
            end_a, end_b = item['symmetric_diode_observation']['stem_ends']
            if left-2 <= centre[0] <= right+2 and end_a[1] <= centre[1] <= end_b[1]:
                footprints.append(item)
        collision = old.get('designator') in counts
        if not footprints and not collision:
            continue
        if (len(footprints) != 1 or old['type'] != 'd' or old.get('value') not in (None, '') or
                not re.match(r'^D\d+', old.get('name') or old.get('designator') or '')):
            return detections, {'added': [], 'reason': 'existing_ownership_conflict'}
        replaced.append(index)
    removed = set(replaced)
    return [item for index, item in enumerate(detections) if index not in removed]+items, {
        'added': [item['designator'] for item in items],
        'replaced': [detections[index]['designator'] for index in replaced]}
