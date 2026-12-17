"""Measure raw two-contact axial symbol ink; does not assign type or polarity."""
import math

import cv2
import numpy as np

from .power import _red_mask


def subtract_measured_body(segment, model):
    """Diagnostic geometry operation; caller must separately establish ownership."""
    axis = model['axis']
    box = model['measured_body_bbox']
    a, b = [list(map(float, point)) for point in segment]
    if (abs(a[1-axis]-b[1-axis]) > 1 or
            any(abs(p[1-axis]-model['green_contacts'][0][1-axis]) > 3 for p in (a, b))):
        return [copy_segment(segment)]
    reverse = a[axis] > b[axis]
    if reverse:
        a, b = b, a
    lo, hi = max(a[axis], box[axis]), min(b[axis], box[axis+2])
    if hi <= lo:
        return [copy_segment(segment)]
    pieces = []
    for start, end in ((a[axis], lo), (hi, b[axis])):
        if end <= start:
            continue
        first, last = [[a[i]+(value-a[axis])/(b[axis]-a[axis])*(b[i]-a[i])
                        for i in (0, 1)] for value in (start, end)]
        pieces.append([first, last])
    if reverse:
        pieces = [piece[::-1] for piece in pieces[::-1]]
    return pieces


def copy_segment(segment):
    return [list(point) for point in segment]


def _contact_pixels(rgb, component, green, allow_color_transition):
    touching = green & cv2.dilate(component, np.ones((3, 3), np.uint8))
    transitions = []
    if not allow_color_transition:
        return touching, transitions
    unknown = cv2.dilate(component, np.ones((3, 3), np.uint8)) & ~component & ~green
    height, width = component.shape
    for y, x in zip(*np.nonzero(unknown)):
        if not (1 <= x < width-1 and 1 <= y < height-1):
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if not (component[y+dy, x+dx] and green[y-dy, x-dx]):
                continue
            red_rgb = rgb[y+dy, x+dx].astype(float)
            green_rgb = rgb[y-dy, x-dx].astype(float)
            delta = red_rgb-green_rgb
            alpha = float(np.dot(rgb[y, x]-green_rgb, delta)/np.dot(delta, delta))
            # Two integer RGB endpoints and their rounded mixture allow at most two levels of error.
            if 0 < alpha < 1 and np.max(np.abs(rgb[y, x]-(green_rgb+alpha*delta))) <= 2:
                touching[y, x] = 1
                transitions.append([int(x), int(y)])
                break
    return touching, transitions


def inventory_axial_symbols(rgb, max_components=256, allow_color_transition=False):
    """Image-only research inventory; candidates have no topology authority."""
    if not isinstance(max_components, int) or isinstance(max_components, bool) or max_components < 1:
        raise ValueError('Inventory budget must be a positive integer')
    if not isinstance(allow_color_transition, bool):
        raise ValueError('Color transition contacts must be boolean')
    red = _red_mask(rgb).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    broad = [i for i in range(1, len(stats))
             if min(stats[i, 2:4]) >= 7 and max(stats[i, 2:4]) <= 512]
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25)).astype(np.uint8)
    eligible = []
    for identity in broad:
        left, top, width, height, _ = map(int, stats[identity])
        x0, y0 = max(0, left-4), max(0, top-4)
        x1, y1 = min(rgb.shape[1], left+width+4), min(rgb.shape[0], top+height+4)
        component = (labels[y0:y1, x0:x1] == identity).astype(np.uint8)
        touching, _ = _contact_pixels(rgb[y0:y1, x0:x1], component, green[y0:y1, x0:x1],
                                     allow_color_transition)
        if cv2.connectedComponents(touching, connectivity=8)[0] == 3:
            eligible.append(identity)
    report = dict(candidates=[], broad_red_components=len(broad), eligible_red_components=len(eligible),
                  budget_exceeded=len(eligible) > max_components,
                  allow_color_transition=allow_color_transition,
                  type_resolved=False, polarity_resolved=False, topology_authority=False)
    if report['budget_exceeded']:
        return report
    for identity in eligible:
        left, top, width, height, _ = map(int, stats[identity])
        x0, y0 = max(0, left-4), max(0, top-4)
        x1, y1 = min(rgb.shape[1], left+width+4), min(rgb.shape[0], top+height+4)
        ys, xs = np.nonzero(labels[y0:y1, x0:x1] == identity)
        # A real ink seed also works for hollow bodies whose bounding centre is white.
        nearest = np.argmin((xs-(left+width/2-x0))**2 + (ys-(top+height/2-y0))**2)
        x, y = int(xs[nearest]), int(ys[nearest])
        model = measure_axial_symbol(rgb[y0:y1, x0:x1], [x-1, y-1, x+1, y+1],
                                     allow_color_transition=allow_color_transition)
        if model is None:
            continue
        for field in ('red_bbox', 'measured_body_bbox'):
            model[field] = [v + (x0 if i % 2 == 0 else y0) for i, v in enumerate(model[field])]
        model['green_contacts'] = [[x+x0, y+y0] for x, y in model['green_contacts']]
        if 'transition_contacts' in model:
            model['transition_contacts'] = [[x+x0, y+y0] for x, y in model['transition_contacts']]
        report['candidates'].append(model)
    return report


def measure_axial_symbol(rgb, box, allow_color_transition=False):
    if not isinstance(allow_color_transition, bool):
        raise ValueError('Color transition contacts must be boolean')
    height, width = rgb.shape[:2]
    centre = [(box[i]+box[i+2])/2 for i in (0, 1)]
    x, y = map(round, centre)
    if not 3 <= x < width-3 or not 3 <= y < height-3:
        return None
    red = _red_mask(rgb).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    identities = set(labels[y-3:y+4, x-3:x+4].ravel())-{0}
    if len(identities) != 1:
        return None
    identity = next(iter(identities))
    left, top, w, h, area = map(int, stats[identity])
    if left == 0 or top == 0 or left+w == width or top+h == height or max(w, h) > 512:
        return None
    component = (labels == identity).astype(np.uint8)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25)).astype(np.uint8)
    # Transition checks are local; the ordinary full-image contact mask is unchanged by default.
    touching = green & cv2.dilate(component, np.ones((3, 3), np.uint8))
    transitions = []
    if allow_color_transition:
        x0, y0 = max(0, left-2), max(0, top-2)
        x1, y1 = min(width, left+w+2), min(height, top+h+2)
        local, points = _contact_pixels(rgb[y0:y1, x0:x1], component[y0:y1, x0:x1],
                                       green[y0:y1, x0:x1], True)
        touching[y0:y1, x0:x1] = local
        transitions = [[x+x0, y+y0] for x, y in points]
    count, _, contact_stats, contact_centres = cv2.connectedComponentsWithStats(touching, 8)
    if count != 3:
        return None
    contacts = sorted(contact_centres[1:].tolist())
    axis = max(range(2), key=lambda i: abs(contacts[1][i]-contacts[0][i]))
    contacts.sort(key=lambda p: p[axis])
    if (abs(contacts[1][1-axis]-contacts[0][1-axis]) > 2 or
            contacts[0][axis] >= box[axis] or contacts[1][axis] <= box[axis+2] or
            math.dist(*contacts) < 20):
        return None
    oriented = component if axis == 1 else component.T
    along_start, along_end = (top, top+h) if axis == 1 else (left, left+w)
    row_widths = []
    for row in oriented[along_start:along_end]:
        positions = np.flatnonzero(row)
        row_widths.append(int(positions[-1]-positions[0]+1) if len(positions) else 0)
    if not row_widths or min(row_widths) == 0:
        return None
    # Both narrow terminal stems must surround a genuinely wider body.
    stem = max(max(row_widths[:3]), max(row_widths[-3:]))
    if stem > 4 or max(row_widths) < max(7, 3*stem):
        return None
    broad_rows = [along_start+i for i, value in enumerate(row_widths) if value > max(4, 2*stem)]
    if not broad_rows:
        return None
    first, last = min(broad_rows), max(broad_rows)
    if first-along_start < 3 or along_end-last-1 < 3:
        return None
    body_bbox = ([left, first, left+w, last+1] if axis == 1
                 else [first, top, last+1, top+h])
    result = {'red_bbox': [left, top, left+w, top+h], 'raw_red_area': area,
            'measured_body_bbox': body_bbox,
            'green_contacts': contacts, 'green_contact_areas': contact_stats[1:, 4].tolist(),
            'axis': axis, 'stem_width': stem, 'max_body_width': max(row_widths),
            'type_resolved': False, 'polarity_resolved': False, 'topology_authority': False}
    if allow_color_transition:
        result['transition_contacts'] = transitions
    return result
