"""Read-only label-to-net proposals through observed wire pixels."""
import math
from collections import defaultdict

import cv2
import numpy as np

from .green_wire_layer import green_wire_mask, wire_mask_segments
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks


def label_net_attachments(output, rgb, readings):
    origin = rgb.shape[0]
    green, _ = green_wire_mask(rgb)
    red_labels, disks = raw_junction_disks(_red_mask(rgb))
    boxes = [[c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for c in output['components'].values()]
    conductive = green.copy()
    for label, disk in disks.items():
        x, y = disk['centre']
        if not any(a-2 <= x <= c+2 and b-2 <= y <= d+2 for a, b, c, d in boxes):
            conductive |= red_labels == label
    _, labels = cv2.connectedComponents(conductive.astype(np.uint8), connectivity=8)

    def nearby(point, radius=1):
        x, y = map(round, point)
        if not 0 <= x < labels.shape[1] or not 0 <= y < labels.shape[0]:
            return set()
        values = labels[max(0, y-radius):min(labels.shape[0], y+radius+1),
                        max(0, x-radius):min(labels.shape[1], x+radius+1)]
        return set(map(int, np.unique(values)))-{0}

    ambiguous = set()
    for crossing in wire_mask_segments(green)['potential_crossings']:
        if crossing['kind'] == 'interior_x':
            ambiguous.update(nearby(crossing['point']))
    owners = defaultdict(set)
    for nid, net in output['nets'].items():
        for edge in net['edges'].values():
            points = [[p['x'], origin-p['y']] for p in edge]
            for point in np.linspace(*points, max(2, math.ceil(math.dist(*points))+1)):
                for label in nearby(point):
                    owners[label].add(nid)
    attachments, rejected = [], []
    for row in readings:
        if not row.get('label'):
            continue
        contact = row['contact']
        direction = {'left': [-1, 0], 'right': [1, 0], 'top': [0, -1], 'bottom': [0, 1]}[contact['side']]
        probe = [contact['point'][k]+2*direction[k] for k in (0, 1)]
        components = nearby(probe)
        if len(components) != 1:
            rejected.append(dict(label=row['label'], reason='ambiguous_pixel_contact'))
            continue
        component = next(iter(components))
        if component in ambiguous or len(owners[component]) != 1:
            rejected.append(dict(label=row['label'], reason='crossing_or_ambiguous_existing_net',
                                 owners=sorted(owners[component])))
            continue
        attachments.append(dict(label=row['label'], net=next(iter(owners[component])),
                                contact=contact, glyph_bbox=row['bbox']))
    conflicts = defaultdict(set)
    for row in attachments:
        conflicts[row['net']].add(row['label'])
    conflicted = {n for n, values in conflicts.items() if len(values) > 1}
    return dict(attachments=[r for r in attachments if r['net'] not in conflicted], rejected=rejected,
                conflicted_nets=sorted(conflicted), network_authority=False, predictions_changed=False,
                boundary='Unique observed pixel-component ownership only. No same-sheet semantic '
                         'scope or network merge is authorized.')
