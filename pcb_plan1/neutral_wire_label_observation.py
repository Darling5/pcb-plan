"""Observe neutral text with a unique nearby green conductor baseline."""
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .gray_net_labels import valid_label
from .lead_owned_words import word_views


def observe_neutral_wire_labels(rgb, texts, blocked_boxes, recognize):
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    neutral = (pixels.max(axis=2) < 225) & (pixels.max(axis=2)-pixels.min(axis=2) <= 25)
    height, width = green.shape
    proposals, jobs = [], []
    for text in texts:
        token = text.get('text')
        if not valid_label(token) or len(token) < 3 or not any(c.isalpha() for c in token):
            continue
        if text.get('score', 0) < .8:
            continue
        a, b, c, d = text['bbox']
        if not (8 <= d-b <= 48 and 12 <= c-a <= 260):
            continue
        cx, cy = (a+c)/2, (b+d)/2
        if any(left <= cx <= right and top <= cy <= bottom
               for left, top, right, bottom in blocked_boxes):
            continue
        x0, y0, x1, y1 = math.floor(a)-2, math.floor(b)-2, math.ceil(c)+2, math.ceil(d)+2
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            continue
        glyph = word_views(rgb, [x0, y0, x1, y1], owned_ink=neutral[y0:y1, x0:x1])
        if glyph is None:
            continue
        gx0, gy0, gx1, gy1 = glyph['glyph_bounds']
        window = max(5, round(.65*(gy1-gy0)))
        bottom = min(height, gy1+window)
        if gy1 >= bottom:
            continue
        baseline = green[gy1:bottom, gx0:gx1]
        rows = np.flatnonzero(baseline.mean(axis=1) >= .7)
        if not len(rows) or len(rows) > 4 or rows[-1]-rows[0]+1 != len(rows):
            continue
        row = int(rows[len(rows)//2])+gy1
        cols = np.flatnonzero(green[row])
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1)+1)
        spanning = [run for run in runs if len(run) and run[0] <= gx0+3 and run[-1] >= gx1-4]
        if len(spanning) != 1:
            continue
        run = spanning[0]
        proposals.append({'literal': token, 'glyph_bbox': glyph['glyph_bounds'],
                          'baseline': [int(run[0]), row, int(run[-1])]})
        jobs.extend(glyph['views'])
    if len(proposals) > 320:
        return {'candidates': [], 'budget_exceeded': True}
    readings = []
    for start in range(0, len(jobs), 160):
        batch = jobs[start:start+160]
        observed = recognize(batch)
        if len(observed) != len(batch):
            raise ValueError('Neutral label OCR result count differs')
        readings.extend(observed)
    for index, row in enumerate(proposals):
        pair = readings[2*index:2*index+2]
        row['readings'] = pair
        row['confirmed'] = all(read.get('text') == row['literal'] and
                               .9 <= read.get('score', 0) <= 1 for read in pair)
    return {'candidates': proposals, 'budget_exceeded': False}


def local_wire_owner_candidates(output, observations, y_origin):
    """Find a unique reported horizontal edge directly underneath each word."""
    from .edarace_bridge import edges_to_lines

    horizontal = []
    for key, net in output['nets'].items():
        for (x1, y1), (x2, y2) in edges_to_lines(net['edges']):
            if abs(y1-y2) <= 1 and abs(x1-x2) >= 4:
                left, right = sorted((x1, x2))
                horizontal.append((key, left, right, y_origin-(y1+y2)/2))
    rows = []
    for observation in observations:
        if not observation['confirmed']:
            continue
        left, y, right = observation['baseline']
        a, _, c, _ = observation['glyph_bbox']
        lo, hi = max(left, a), min(right, c)
        if hi-lo < 8:
            continue
        scores = {}
        for key, edge_left, edge_right, edge_y in horizontal:
            if abs(edge_y-y) > 2:
                continue
            overlap = min(hi, edge_right)-max(lo, edge_left)
            if overlap >= max(8, .5*(hi-lo)):
                scores[key] = max(scores.get(key, 0), overlap)
        rows.append({'label': observation['literal'], 'glyph_bbox': observation['glyph_bbox'],
                     'owner_candidates': sorted(scores), 'overlap_by_net': scores})
    return rows


def merge_observed_neutral_aliases(output, observations, y_origin):
    """Join one observed wire to one already emitted bare-label alias."""
    from .edarace_bridge import parse_hypergraph
    from .gray_port_output import merge_verified_label_groups

    members = {key: parse_hypergraph(net['hyperGraph']) for key, net in output['nets'].items()}
    member_counts = Counter(ref for group in members.values() for ref in set(group))
    observed = defaultdict(set)
    for row in local_wire_owner_candidates(output, observations, y_origin):
        if len(row['owner_candidates']) == 1:
            observed[row['label']].update(row['owner_candidates'])
    aliases = defaultdict(set)
    net_labels = defaultdict(set)
    for net, refs in members.items():
        for ref in refs:
            cid, _, _ = ref.rpartition('.')
            item = output['components'].get(cid, {})
            value = item.get('value')
            if not valid_label(value) or item.get('type') not in (
                    'net_short', 'net_input', 'net_output', 'net_bidirection', 'v', 'gnd'):
                continue
            net_labels[net].add(value)
            if item['type'] == 'net_short' and member_counts[ref] == 1:
                aliases[value].add(net)

    candidates = {}
    for label, wire_nets in observed.items():
        known = aliases[label]
        new_nets = wire_nets-known
        if len(known) != 1 or len(new_nets) != 1:
            continue
        pair = known | new_nets
        if any(net_labels[net]-{label} for net in pair):
            continue
        if any(not any(member_counts[ref] == 1 for ref in members[net]) for net in pair):
            continue
        candidates[label] = pair
    claims = Counter(net for pair in candidates.values() for net in pair)
    groups = {label: [next(ref for ref in members[net] if member_counts[ref] == 1)
                      for net in sorted(pair)]
              for label, pair in candidates.items() if all(claims[net] == 1 for net in pair)}
    return merge_verified_label_groups(output, groups)
