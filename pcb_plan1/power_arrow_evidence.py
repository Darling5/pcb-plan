"""Raw-ink evidence for open arrow power symbols; no identity or topology edits."""
import cv2
import copy
import math
from collections import Counter
import numpy as np

from .power import _red_mask, voltage_body_contact


def arrow_body_candidates(rgb):
    red = _red_mask(rgb).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    bodies = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if not (7 <= width <= 100 and 7 <= height <= 100):
            continue
        if x == 0 or y == 0 or x + width == red.shape[1] or y + height == red.shape[0]:
            continue
        mask = labels[y:y+height, x:x+width] == index
        rotations = []
        for rotation in range(4):
            view = np.rot90(mask, rotation)
            h, w = view.shape
            if not .3 <= w / h <= 1.2:
                continue
            rows = [np.flatnonzero(row) for row in view]
            if any(not len(row) for row in rows):
                continue
            spans = np.array([row[-1]-row[0]+1 for row in rows])
            # The widest part can occupy several raster rows; the stem starts
            # after the entire shoulder band, not after its first maximum.
            shoulder = int(np.flatnonzero(spans == spans.max())[-1])
            if not max(3, .15*h) <= shoulder <= .6*h:
                continue
            stem_width = float(np.median([len(row) for row in rows[-max(2, h//4):]]))
            tail = rows[shoulder+max(2, math.ceil(stem_width)+1):]
            if len(tail) < .3*h or any(len(row) > max(3, .2*w) for row in tail):
                continue
            centre = float(np.median(np.concatenate(tail)))
            if abs(centre-(w-1)/2) > 1.5:
                continue
            if any(abs(float(row.mean())-centre) > 1 for row in tail):
                continue
            if spans[0] > max(3, .25*w) or np.any(np.diff(spans[:shoulder+1]) < -1):
                continue
            head = rows[1:shoulder+1]
            if any(abs((row[0]+row[-1])/2-centre) > 1.5 for row in head):
                continue
            # Separate branches distinguish an open arrow from a filled triangle or T.
            split_rows = sum(len(np.split(row, np.flatnonzero(np.diff(row)>1)+1)) >= 3
                             for row in head)
            if split_rows < max(2, .2*len(head)):
                continue
            rotations.append(rotation)
        if len(rotations) == 1:
            bodies.append(dict(bbox=[int(x), int(y), int(x+width), int(y+height)],
                               rotation=rotations[0], red_pixels=int(area),
                               evidence='open_arrow_raw_ink'))
    return bodies


def arrow_contact_candidates(rgb, segments):
    """Require measured stem-end continuity into an aligned green wire."""
    evidence = []
    for body in arrow_body_candidates(rgb):
        contact = voltage_body_contact(rgb, body, segments)
        if contact is not None:
            evidence.append(dict(body=body, contact=contact))
    return evidence


def lateral_label_alignment(anchor, body, direction):
    """Bounded side-label geometry only; callers must establish unique ownership."""
    score=anchor.get('score',0)
    if (not isinstance(score,(int,float)) or isinstance(score,bool) or
            not math.isfinite(score) or not .9<=score<=1):
        return False
    box=anchor.get('bbox',[])
    if len(box)!=4 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in box):
        return False
    a,b,c,d=body;left,top,right,bottom=box;dx,dy=direction
    if direction not in ([0,1],[0,-1],[1,0],[-1,0]):return False
    if left>=right or top>=bottom:return False
    x,y=(left+right)/2,(top+bottom)/2;cx,cy=(a+c)/2,(b+d)/2
    breadth=c-a if dy else d-b;length=d-b if dy else c-a
    along=(x-cx)*dx+(y-cy)*dy
    low,high,start,end,centre=(a,c,left,right,x) if dy else (b,d,top,bottom,y)
    gap=max(low-end,start-high,0)
    intrusion=max(0,min(high,end)-max(low,start))
    overlap=min(d,bottom)-max(b,top) if dy else min(c,right)-max(a,left)
    return (breadth>0 and length>0 and overlap>0 and
            (centre<low or centre>high) and gap<=2*breadth and
            intrusion<=.75*breadth and -length<=along<=.25*length)


def _label_alignment(anchor, body, direction):
    box = anchor['bbox']
    centre = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    dx, dy = direction
    mid = [(body[0]+body[2]-1)/2, (body[1]+body[3]-1)/2]
    delta = [centre[i]-mid[i] for i in range(2)]
    length = body[3]-body[1] if dy else body[2]-body[0]
    breadth = body[2]-body[0] if dy else body[3]-body[1]
    along = delta[0]*dx+delta[1]*dy
    across = abs(delta[0]*dy-delta[1]*dx)
    return (-2*length <= along <= -.25*length and
            across <= max(.8*breadth, .75*(box[3]-box[1])))


def seed_arrow_power_contacts(detections, rgb, *, lateral_labels=False):
    """Supply measured endpoints before extraction; never create wire segments."""
    if type(lateral_labels) is not bool:raise ValueError('Lateral arrow labels require boolean opt-in')
    from .power import raw_voltage_body_contact
    from .symbol_ownership import enclosure_evidence
    result = copy.deepcopy(detections)
    evidence = []
    for body in arrow_body_candidates(rgb):
        contact = raw_voltage_body_contact(rgb, body)
        if contact is not None and not enclosure_evidence(rgb, body['bbox']):
            evidence.append(dict(body=body, contact=contact))
    points = [p['point'] for item in detections for p in item.get('pins', [])]
    plans = []
    for index, item in enumerate(detections):
        if item.get('type') != 'v' or item.get('pins') or not item.get('text_anchor'):
            continue
        matches = []
        for candidate_index, candidate in enumerate(evidence):
            box = candidate['body']['bbox']
            if not (_label_alignment(item['text_anchor'], box, candidate['contact']['direction']) or
                    lateral_labels and lateral_label_alignment(item['text_anchor'], box,
                                                                candidate['contact']['direction'])):
                continue
            if any(math.dist(candidate['contact']['point'], p) <= 2 for p in points):
                continue
            if any(j != index and min(box[2], other['bbox'][2]) > max(box[0], other['bbox'][0])
                   and min(box[3], other['bbox'][3]) > max(box[1], other['bbox'][1])
                   for j, other in enumerate(detections)):
                continue
            matches.append(candidate_index)
        if len(matches) == 1:
            plans.append((index, matches[0]))
    claims = Counter(candidate for _, candidate in plans)
    changes = []
    for index, candidate_index in plans:
        if claims[candidate_index] != 1:
            continue
        item, candidate = result[index], evidence[candidate_index]
        item['pins'] = [dict(number='1', name='Pin1', point=list(candidate['contact']['point']))]
        item['bbox'] = list(candidate['body']['bbox'])
        item['wire_bbox'] = list(item['bbox'])
        item['centre'] = [(item['bbox'][0]+item['bbox'][2])/2,
                          (item['bbox'][1]+item['bbox'][3])/2]
        changes.append(dict(component=item['designator'], evidence=candidate))
    return result, dict(changes=changes, raw_contact_candidates=len(evidence))


def recover_missing_arrow_pins(detections, pins, segments, rgb, *, components, junctions,
                               support_segments=None):
    """Attach uniquely labelled measured arrows before graph construction."""
    from .power import _voltage_projection_plan
    from .symbol_ownership import enclosure_evidence
    from .topology import project, segment_hits
    bodies = arrow_body_candidates(rgb)
    evidence, unsupported = [], []
    for body in bodies:
        contact = voltage_body_contact(rgb, body, segments if support_segments is None else support_segments)
        if contact is None:
            unsupported.append(body['bbox'])
        else:
            evidence.append(dict(body=body, contact=contact))
    decisions = {}
    choices = []
    for item in detections:
        anchor = item.get('text_anchor')
        if item.get('type') != 'v':
            continue
        cid = item['designator']
        decisions[cid] = dict(status='rejected', reason='missing_text_anchor')
        if not anchor:
            continue
        if item.get('pins'):
            decisions[cid]['reason'] = 'declared_pins_present'
            continue
        matches = []
        gates = Counter()
        for index, candidate in enumerate(evidence):
            body = candidate['body']['bbox']
            if not _label_alignment(anchor, body, candidate['contact']['direction']):
                gates['label_geometry'] += 1
                continue
            if enclosure_evidence(rgb, body):
                gates['enclosed_body'] += 1
                continue
            if any(owner != cid and min(body[2], other['bbox'][2]) > max(body[0], other['bbox'][0])
                   and min(body[3], other['bbox'][3]) > max(body[1], other['bbox'][1])
                   for owner, other in components.items()):
                gates['body_owned_by_other_component'] += 1
                continue
            matches.append(index)
        if len(matches) == 1:
            choices.append((item, matches[0]))
            decisions[cid] = dict(status='matched', body=evidence[matches[0]]['body']['bbox'])
        else:
            decisions[cid] = dict(status='rejected', reason='no_unique_label_body',
                                  matching_bodies=len(matches), gate_counts=dict(gates))
    claims = Counter(index for _, index in choices)
    plans = []
    red = _red_mask(rgb)
    for item, index in choices:
        cid = item['designator']
        if claims[index] != 1:
            decisions[cid].update(status='rejected', reason='multiple_labels_claim_body')
            continue
        if pins.get(cid):
            decisions[cid].update(status='skipped', reason='existing_pin_group')
            continue
        candidate = evidence[index]
        others = [[p['point']['x'], p['point']['y']]
                  for owner, group in pins.items() if owner != cid for p in group.values()]
        if any(math.dist(candidate['contact']['point'], p) <= 2 for p in others):
            decisions[cid].update(status='rejected', reason='contact_owned_by_other_pin')
            continue
        if any(math.dist(candidate['contact']['point'], node['point']) <= 2 for node in junctions):
            decisions[cid].update(status='rejected', reason='contact_at_junction')
            continue
        updates, reason = _voltage_projection_plan(red, candidate['body'],
                                                   candidate['contact'], segments, others)
        if reason:
            decisions[cid].update(status='rejected', reason=reason)
            continue
        if any(project(node['point'], [u['before'], u['after']])[0] <= 2
               for node in junctions for u in updates):
            decisions[cid].update(status='rejected', reason='removed_interval_has_junction')
            continue
        if any(project(p, [u['before'], u['after']])[0] <= 2 for p in others for u in updates):
            decisions[cid].update(status='rejected', reason='removed_interval_has_other_pin')
            continue
        if support_segments is not None and any(
                math.dist(hit, candidate['contact']['point']) > 1e-7
                for u in updates for wire in support_segments if wire not in segments
                for hit in segment_hits([u['before'], u['after']], wire)):
            decisions[cid].update(status='rejected', reason='removed_interval_has_connector_crossing')
            continue
        plans.append((item, candidate, updates))
    wire_claims = Counter((u['wire'], u['end']) for _, _, updates in plans for u in updates)
    committed = []
    for item, candidate, updates in plans:
        if any(wire_claims[u['wire'], u['end']] != 1 for u in updates):
            decisions[item['designator']].update(status='rejected', reason='multiple_wire_endpoint_claims')
            continue
        cid = item['designator']
        x, y = candidate['contact']['point']
        pins[cid] = {'pin_1': {'pinname': 'Pin1', 'point': {'x': float(x), 'y': float(y)}}}
        item['bbox'] = list(candidate['body']['bbox'])
        components[cid]['bbox'] = list(item['bbox'])
        for update in updates:
            segments[update['wire']][update['end']] = list(update['after'])
        committed.append(dict(component=cid, evidence=candidate, wire_updates=updates))
        decisions[cid].update(status='committed')
    return dict(changes=committed, decisions=decisions, body_count=len(bodies),
                contact_count=len(evidence), bodies_without_contact=unsupported,
                emitted_segment_count=len(segments),
                support_segment_count=len(segments if support_segments is None else support_segments))
