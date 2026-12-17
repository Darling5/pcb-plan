"""Measure visible contacts on one closed triangular body, without assigning IDs."""
import cv2
import numpy as np
import math

from .power import _red_mask
from .axial_symbol_evidence import _contact_pixels


def number_patches(rgb, geometry):
    """Locate exterior numeral patches from measured contact rays, not pin tables."""
    polygon = np.asarray(geometry['polygon'], dtype=float)
    red = _red_mask(rgb).astype(np.uint8)
    _, labels = cv2.connectedComponents(red, 8)
    identities = []
    for x, y in polygon:
        x, y = round(x), round(y)
        identities.append(set(labels[y-3:y+4, x-3:x+4].ravel())-{0})
    body = set.intersection(*identities)
    if len(body) != 1:
        raise ValueError('Non-exclusive triangular body')
    allowed = red.astype(bool) & ~np.isin(labels, list(body))
    vectors = {'left': (1, 0), 'right': (-1, 0), 'top': (0, 1), 'bottom': (0, -1)}
    output = []
    for contact in geometry['contacts']:
        point = np.asarray(contact['point'], dtype=float)
        direction = np.asarray(vectors[contact['side']], dtype=float)
        intersections = []
        for first, last in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = last-first
            matrix = np.column_stack((direction, -edge))
            if abs(float(np.linalg.det(matrix))) < 1e-8:
                continue
            distance, fraction = np.linalg.solve(matrix, first-point)
            if distance > 0 and -.001 <= fraction <= 1.001:
                intersections.append(float(distance))
        if not intersections or not 8 <= min(intersections) <= 120:
            raise ValueError('Unsupported contact ray')
        distance = min(intersections)
        entry = point+distance*direction
        offset = max(12, min(40, .9*distance))
        if contact['side'] in ('left', 'right'):
            bounds = [math.floor(min(point[0], entry[0])), math.floor(point[1]-offset),
                      math.ceil(max(point[0], entry[0]))+1, math.floor(point[1])+1]
        else:
            bounds = [math.floor(point[0]-offset), math.floor(min(point[1], entry[1])),
                      math.floor(point[0])+1, math.ceil(max(point[1], entry[1]))+1]
        a, b, c, d = bounds
        if not 0 <= a < c <= rgb.shape[1] or not 0 <= b < d <= rgb.shape[0]:
            raise ValueError('Truncated numeral patch')
        patch = rgb[b:d, a:c].copy()
        patch[~allowed[b:d, a:c]] = 255
        output.append({'contact': contact, 'bounds': bounds, 'patch': patch})
    return output


def measure_triangle_contacts(rgb, enclosure, *, allow_two_contacts=False,
                              allow_blue_no_connect=False):
    polygon = np.asarray(enclosure['polygon'], dtype=float)
    if polygon.shape != (3, 2) or not np.isfinite(polygon).all():
        return None
    red = _red_mask(rgb).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    choices = []
    for x, y in polygon:
        x, y = round(x), round(y)
        if not 3 <= x < rgb.shape[1]-3 or not 3 <= y < rgb.shape[0]-3:
            return None
        choices.append(set(labels[y-3:y+4, x-3:x+4].ravel())-{0})
    common = set.intersection(*choices)
    if len(common) != 1:
        return None
    identity = common.pop()
    x, y, w, h, _ = map(int, stats[identity])
    if max(w, h) > 600 or min(w, h) < 16:
        return None
    a, b, c, d = max(0, x-4), max(0, y-4), min(rgb.shape[1], x+w+4), min(rgb.shape[0], y+h+4)
    if a == 0 or b == 0 or c == rgb.shape[1] or d == rgb.shape[0]:
        return None
    crop = rgb[b:d, a:c]
    pixels = crop.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25)).astype(np.uint8)
    component = (labels[b:d, a:c] == identity).astype(np.uint8)
    touching, transitions = _contact_pixels(crop, component, green, True)
    count, _, areas, centers = cv2.connectedComponentsWithStats(touching, 8)
    if not 1 <= count-1 <= 16:
        return None
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    contacts = []
    for index, (xx, yy) in enumerate(centers[1:], 1):
        point = [float(xx+a), float(yy+b)]
        sides = [name for name, yes in (('left', point[0] < low[0]-2),
                 ('right', point[0] > high[0]+2), ('top', point[1] < low[1]-2),
                 ('bottom', point[1] > high[1]+2)) if yes]
        if len(sides) != 1 or areas[index, 4] > 20:
            return None
        contacts.append({'point': point, 'side': sides[0], 'area': int(areas[index, 4])})
    if allow_two_contacts and allow_blue_no_connect and len(contacts) == 1:
        marker = _opposite_blue_marker(rgb, component, contacts[0], a, b, low, high)
        if marker is not None:
            contacts.append(marker)
    if len(contacts) < (2 if allow_two_contacts else 3):
        return None
    return {'polygon': polygon.tolist(), 'red_bbox': [x, y, x+w, y+h], 'contacts': contacts,
            'transition_contacts': [[xx+a, yy+b] for xx, yy in transitions],
            'identity_resolved': False, 'type_resolved': False, 'topology_authority': False}


def _opposite_blue_marker(rgb, component, contact, left, top, low, high):
    from .lead_owned_words import _terminal_nc_ink

    side = contact['side']
    if side not in ('left', 'right'):
        return None
    opposite = 'right' if side == 'left' else 'left'
    direction = 1 if opposite == 'right' else -1
    row = round(contact['point'][1]-top)
    columns = np.flatnonzero(component[row-2:row+3].any(axis=0))
    if not len(columns):
        return None
    endpoint = int(columns[-1] if direction == 1 else columns[0])
    boundary = high[0] if direction == 1 else low[0]
    if not 8 <= direction*(endpoint+left-boundary) <= 120:
        return None
    lead_columns = [endpoint-direction*step for step in range(8)]
    if not component[row-2:row+3, lead_columns].any(axis=0).all():
        return None
    x, y = endpoint+left+direction, row+top
    if not 12 <= x < rgb.shape[1]-12 or not 12 <= y < rgb.shape[0]-12:
        return None
    marker = _terminal_nc_ink(rgb[y-12:y+13, x-12:x+13], [(12, 12)])
    yy, xx = np.nonzero(marker)
    if not len(xx):
        return None
    return {'point': [float(xx.mean()+x-12), float(yy.mean()+y-12)], 'side': opposite,
            'area': int(len(xx)), 'no_connect': True}
