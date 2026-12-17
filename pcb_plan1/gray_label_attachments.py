"""Bind reviewed labels to unique pins via straight visible green components."""
from collections import defaultdict

import cv2
import numpy as np

from .gray_net_labels import eligible_label_valid


def attach(rgb, readings, pins, *,trace_green=False,junctions=(),trace_enclosed_only=False,power_local=False):
    if any(type(v) is not bool for v in (trace_green,trace_enclosed_only,power_local)):
        raise ValueError('Green label tracing requires boolean opt-in')
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+15)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(green, 8)
    accepted, rejected = [], []
    height, width = labels.shape
    ambiguous=set()
    if trace_green:
        from .green_wire_layer import wire_mask_segments
        from .measured_green_junctions import observe_green_junctions
        raw_junctions=observe_green_junctions(green.astype(bool))['nodes']
        for crossing in wire_mask_segments(green.astype(bool))['potential_crossings']:
            raw_connected=any(
                j.get('connected') is True and np.linalg.norm(
                    np.array(j['point'])-crossing['point'])<=2 for j in raw_junctions)
            upstream_rejects=any(
                j.get('connected') is False and np.linalg.norm(
                    np.array(j['point'])-crossing['point'])<=2 for j in junctions)
            if crossing['kind']=='interior_x' and (not raw_connected or upstream_rejects):
                x,y=map(round,crossing['point'])
                ambiguous.update(int(n) for n in np.unique(labels[max(0,y-1):y+2,max(0,x-1):x+2]) if n)
    def nearby_components(point):
        x,y=map(round,point)
        if not 0<=x<width or not 0<=y<height:return set()
        return {int(n) for n in np.unique(labels[max(0,y-2):min(height,y+3),
                    max(0,x-2):min(width,x+3)]) if n}
    for row in readings:
        token = row.get('eligible_label')
        if not eligible_label_valid(row):
            continue
        x, y = row['contact']['point']
        direction = -1 if row['contact']['side'] == 'left' else 1
        nearby = {int(labels[yy, xx]) for yy in range(max(0, round(y)-1), min(height, round(y)+2))
                  for xx in [round(x)+direction] if 0 <= xx < width and labels[yy, xx]}
        if len(nearby) != 1:
            rejected.append(dict(label=token, reason='ambiguous_wire_contact'))
            continue
        component = nearby.pop()
        left, top, w, h, _ = stats[component]
        if trace_green and (not trace_enclosed_only or row.get('outline_polygon')):
            if component in ambiguous:
                rejected.append(dict(label=token,reason='unresolved_x_crossing'))
                continue
            owners=[pin['member'] for pin in pins if nearby_components(pin['point'])=={component}]
            if not owners:
                rejected.append(dict(label=token,reason='no_observed_terminal_owner'))
                continue
            # Distinct pin identities at the same observed endpoint are not
            # independent evidence of a branch.
            owned=[pin for pin in pins if pin['member'] in owners]
            if any(sum(np.linalg.norm(np.array(p['point'])-q['point'])<=2 for q in owned)>1 for p in owned):
                rejected.append(dict(label=token,reason='ambiguous_terminal_endpoint'))
                continue
            accepted.extend(dict(label=token,member=owner,contact=list(row['contact']['point']),
                wire_bbox=[int(left),int(top),int(left+w),int(top+h)]) for owner in sorted(set(owners)))
            continue
        if h > 5 or top < y-2 or top+h-1 > y+2:
            rejected.append(dict(label=token, reason='wire_not_straight'))
            continue
        owners = []
        for pin in pins:
            px, py = pin['point']
            if abs(py-y) > 2 or direction*(px-x) < 2:
                continue
            endpoint = left if direction < 0 else left+w-1
            if abs(px-endpoint) > 2:
                continue
            if any(labels[yy, xx] == component
                   for yy in range(max(0, round(py)-2), min(height, round(py)+3))
                   for xx in range(max(0, round(px)-2), min(width, round(px)+3))):
                owners.append(pin['member'])
        if len(owners) == 1:
            accepted.append(dict(label=token, member=owners[0], contact=list(row['contact']['point']),
                                 wire_bbox=[int(left), int(top), int(left+w), int(top+h)]))
        else:
            rejected.append(dict(label=token, reason='missing_or_ambiguous_pin', owners=owners))
    identities = defaultdict(set)
    for row in accepted:
        identities[row['member']].add(row['label'])
    conflicts = {m for m, names in identities.items() if len(names) != 1}
    groups = defaultdict(set)
    for row in accepted:
        if row['member'] not in conflicts:
            groups[row['label']].add(row['member'])
    if power_local:
        from .power import is_power_network_label
        groups={k:v for k,v in groups.items() if not is_power_network_label(k)}
    return dict(groups={k: sorted(v) for k, v in sorted(groups.items()) if len(v) >= 2},
                attachments=accepted, rejected=rejected, conflicted_members=sorted(conflicts),
                prediction_modified=False)
