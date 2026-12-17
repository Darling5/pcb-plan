"""Restore visible short wire segments without changing network membership."""


import copy
from collections import Counter
import math

import numpy as np

from .power import _red_mask
from .topology import project
from .wire import DEFAULT_PIN_LEAD_MIN
from .wire_refinement import REF


def world_segment(segment, origin):
    return [[float(x), float(origin - y)] for x, y in segment]


def colour_support(red, green, segment):
    count = max(2, math.ceil(math.dist(*segment)) + 1)
    hits = {"red": 0, "green": 0}
    for x, y in zip(np.linspace(segment[0][0], segment[1][0], count),
                    np.linspace(segment[0][1], segment[1][1], count)):
        x, y = round(x), round(y)
        if not 0 <= x < red.shape[1] or not 0 <= y < red.shape[0]:
            return {"out_of_bounds": True, "red_support": None, "green_support": None}
        for name, mask in (("red", red), ("green", green)):
            hits[name] += bool(mask[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any())
    return {"out_of_bounds": False, **{name + "_support": value / count for name, value in hits.items()}}


def collinear_coverage(edge, candidates, tolerance=2.0):
    a, b = edge
    if abs(a[1] - b[1]) <= 1 and abs(a[0] - b[0]) > 1:
        axis, cross = 0, 1
    elif abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) > 1:
        axis, cross = 1, 0
    else:
        return 0.0
    lo, hi = sorted((a[axis], b[axis]))
    intervals = []
    for candidate in candidates:
        if candidate is None:
            continue
        c, d = candidate
        if max(abs(c[cross] - a[cross]), abs(d[cross] - a[cross])) > tolerance:
            continue
        start, stop = max(lo, min(c[axis], d[axis])), min(hi, max(c[axis], d[axis]))
        if stop > start:
            intervals.append((start, stop))
    covered, end = 0.0, lo
    for start, stop in sorted(intervals):
        covered += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return covered / (hi - lo)


def raw_colour_connected(red, green, segment):
    """Use undilated colour pixels in a thin corridor, not occupancy samples."""
    import cv2

    left = math.floor(min(p[0] for p in segment)) - 2
    top = math.floor(min(p[1] for p in segment)) - 2
    right = math.ceil(max(p[0] for p in segment)) + 3
    bottom = math.ceil(max(p[1] for p in segment)) + 3
    if left < 0 or top < 0 or right > red.shape[1] or bottom > red.shape[0]:
        return False
    points = [(round(x - left), round(y - top)) for x, y in segment]
    corridor = np.zeros((bottom - top, right - left), dtype=np.uint8)
    cv2.line(corridor, points[0], points[1], 1, thickness=3)
    _, labels = cv2.connectedComponents(
        ((red[top:bottom, left:right] | green[top:bottom, left:right]) &
         (corridor > 0)).astype(np.uint8), connectivity=8)
    found = [set(np.unique(labels[y - 1:y + 2, x - 1:x + 2])) - {0} for x, y in points]
    return len(found[0] & found[1]) == 1


def net_geometry(prediction):
    result = {}
    for name, net in prediction['nets'].items():
        pins = []
        for cid, number in REF.findall(net.get('hyperGraph', '')):
            pin = prediction['pins'].get(cid, {}).get('pin_' + number)
            if pin:
                p = pin['point']
                pins.append((p['x'], p['y']))
        edges = [[(p['x'], p['y']) for p in edge] for edge in net['edges'].values()]
        result[name] = {'pins': pins, 'edges': edges}
    return result


def network_evidence(segment, geometry, tolerance=2.):
    """Describe physical contacts only; a net identity is not an output proposal."""
    contacts = []
    for point in segment:
        contacts.append(sorted(name for name, item in geometry.items() if
                               any(math.dist(point, pin) <= tolerance for pin in item['pins']) or
                               any(project(point, edge)[0] <= tolerance for edge in item['edges'])))
    coverage = {name: collinear_coverage(segment, item['edges']) for name, item in geometry.items()}
    covering = sorted(name for name, value in coverage.items() if value >= .9)
    if any(len(names) > 1 for names in contacts):
        state = 'ambiguous_contact'
    elif not all(contacts):
        state = 'unanchored_or_one_sided'
    elif contacts[0] != contacts[1]:
        state = 'different_networks'
    elif covering:
        state = 'already_covered'
    else:
        state = 'same_unique_network_uncovered'
    return {'endpoint_net_contacts': contacts, 'coverage_by_net': coverage,
            'covering_nets': covering, 'network_state': state}


def wire_error(a, b):
    return min(max(math.dist(a[0], b[0]), math.dist(a[1], b[1])),
               max(math.dist(a[0], b[1]), math.dist(a[1], b[0])))


def endpoint_has_wire_contact(red, green, point, other):
    """Accept green contact or a round red junction, not an interior red lead."""
    x, y = map(round, point)
    if not 0 <= x < red.shape[1] or not 0 <= y < red.shape[0]:
        return False
    length = math.dist(point, other)
    if length < 5:
        return False
    dx, dy = (other[0] - point[0]) / length, (other[1] - point[1]) / length
    hits = []
    for offset in range(5):
        xx, yy = round(point[0] + offset * dx), round(point[1] + offset * dy)
        hits.append(bool(green[max(0, yy - 1):yy + 2, max(0, xx - 1):xx + 2].any()))
    if any(all(hits[start:start + 3]) for start in range(3)):
        return True
    if not (12 <= x < red.shape[1] - 12 and 12 <= y < red.shape[0] - 12 and red[y, x]):
        return False
    import cv2

    patch = red[y - 12:y + 13, x - 12:x + 13]
    radii = cv2.distanceTransform(patch.astype(np.uint8), cv2.DIST_L2, 5)
    # Find a nearby disk core; empty diagonals distinguish a disk from a body.
    radius, _, cx, cy = max((float(radii[yy, xx]), -math.hypot(xx - 12, yy - 12), xx, yy)
                            for yy in range(11, 14) for xx in range(11, 14))
    if not 3 <= radius <= 9:
        return False
    distance = max(3, math.floor(radius - .5))
    corners = [(cx + dx * r, cy + dy * r) for dx, dy in
               ((-1, -1), (-1, 1), (1, -1), (1, 1)) for r in (distance, distance + 2)]
    return sum(bool(patch[yy, xx]) for xx, yy in corners) <= 2


def restore_short_connectors(prediction, rgb, connectors, origin, max_length=32,
                             *, junction_colour_roles=False):
    if type(junction_colour_roles) is not bool:
        raise ValueError('junction_colour_roles must be a boolean')
    result = copy.deepcopy(prediction)
    geometry = net_geometry(prediction)
    red = _red_mask(rgb)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    proposals, reasons = [], Counter()
    role_attempts = 0
    for image_segment in sorted(connectors):
        length = math.dist(*image_segment)
        if not DEFAULT_PIN_LEAD_MIN <= length < max_length:
            reasons['outside_length_range'] += 1
            continue
        segment = world_segment(image_segment, origin)
        evidence = network_evidence(segment, geometry)
        if evidence['network_state'] != 'same_unique_network_uncovered':
            reasons[evidence['network_state']] += 1
            continue
        support = colour_support(red, green, image_segment)
        rejection = ('not_majority_green' if support['green_support'] is None or
                     support['green_support'] < .5 else
                     'raw_colour_disconnected' if not raw_colour_connected(red, green, image_segment)
                     else None)
        role_proof = None
        if rejection and junction_colour_roles and role_attempts < 128:
            from .junction_short_wire_evidence import observe_junction_short_wire
            role_attempts += 1
            # A bounded raw crop retains the full possible disk around either end.
            left = max(0, math.floor(min(p[0] for p in image_segment)) - 24)
            top = max(0, math.floor(min(p[1] for p in image_segment)) - 24)
            right = min(rgb.shape[1], math.ceil(max(p[0] for p in image_segment)) + 25)
            bottom = min(rgb.shape[0], math.ceil(max(p[1] for p in image_segment)) + 25)
            boxes = [[a-left, origin-d-top, c-left, origin-b-top]
                     for component in prediction['components'].values()
                     for a, b, c, d in [component['bbox']]]
            role_proof = observe_junction_short_wire(
                rgb[top:bottom, left:right],
                [[x-left, y-top] for x, y in image_segment], body_boxes=boxes)
            role_proof = dict(role_proof, crop_origin=[left, top])
            if role_proof['accepted']:
                rejection = None
        if rejection:
            reasons[rejection] += 1
            continue
        a, b = image_segment
        if not (endpoint_has_wire_contact(red, green, a, b) and
                endpoint_has_wire_contact(red, green, b, a)):
            reasons['endpoint_without_wire_contact'] += 1
            continue
        if any(wire_error(segment, edge) <= 5 for item in geometry.values() for edge in item['edges']):
            reasons['existing_endpoint_equivalent'] += 1
            continue
        if any(wire_error(segment, row['segment']) <= 5 for row in proposals):
            reasons['duplicate_proposal'] += 1
            continue
        proposals.append({'net': evidence['endpoint_net_contacts'][0][0], 'segment': segment,
                          'image_segment': image_segment, 'colour_support': support,
                          **({'junction_colour_role_proof': role_proof} if role_proof else {})})
    for row in proposals:
        edges = result['nets'][row['net']]['edges']
        index = 1
        while 'edge_' + str(index) in edges:
            index += 1
        edges['edge_' + str(index)] = [{'x': x, 'y': y} for x, y in row['segment']]
    return result, {'added': proposals, 'rejected': dict(reasons)}
