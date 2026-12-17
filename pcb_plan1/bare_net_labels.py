"""Pixel-supported bare net labels; no source annotations or model lookup."""
import math

import cv2
import numpy as np

from pcb_plan1.gray_label_attachments import attach
from pcb_plan1.gray_net_labels import valid_label


def propose(rgb, texts, pins, boxes):
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+15)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(green, 8)
    height, width = labels.shape
    rows = []
    for text in texts:
        token = text.get('text')
        if not valid_label(token) or len(token) < 3 or text.get('score', 0) < .95:
            continue
        a, b, c, d = text['bbox']
        if not (8 <= d-b <= 45 and 15 <= c-a <= 220):
            continue
        cx, cy = (a+c)/2, (b+d)/2
        if any(x <= cx <= z and y <= cy <= w for x, y, z, w in boxes):
            continue
        x0, y0 = max(0, math.floor(a)), max(0, math.floor(b))
        x1, y1 = min(width, math.ceil(c)), min(height, math.ceil(d))
        patch = pixels[y0:y1, x0:x1]
        if not patch.size:
            continue
        # OCR rectangles include the wire baseline; do not count it as text ink.
        ink = (patch.min(axis=2) < 180) & ~green[y0:y1, x0:x1].astype(bool)
        neutral = (patch.max(axis=2)-patch.min(axis=2) <= 25) & ink
        if ink.sum() < 5 or neutral.sum()/ink.sum() < .7:
            continue
        ids = set(int(value) for value in np.unique(labels[
            max(0, math.floor(b+.6*(d-b))):min(height, math.ceil(d)+4), x0:x1]) if value)
        matches = []
        for index in ids:
            left, top, w, h, _ = map(int, stats[index])
            right = left+w-1
            if h > 5 or left > a+6 or right < c-6:
                continue
            if not b+.6*(d-b) <= top+(h-1)/2 <= d+3:
                continue
            # The text must start at one end, not annotate a long crossing wire.
            contacts = []
            if abs(left-a) <= 6 and right >= c+3:
                contacts.append(dict(side='right', point=[left-1, top+(h-1)/2]))
            if abs(right-c) <= 6 and left <= a-3:
                contacts.append(dict(side='left', point=[right+1, top+(h-1)/2]))
            for contact in contacts:
                row = dict(bbox=list(text['bbox']), raw_text=token, eligible_label=token,
                           score=text['score'], contact=contact)
                bound = attach(rgb, [row], pins)
                if len(bound['attachments']) == 1:
                    matches.append(row)
        if len(matches) == 1:
            rows.append(matches[0])
    return dict(candidates=rows, provisional=attach(rgb, rows, pins),
                recognition_recheck_pending=True, prediction_modified=False,
                networks_modified=False, source_reference_used=False)


def prediction_geometry(doc, height):
    boxes = [[a, height-d, c, height-b] for component in doc['components'].values()
             if component['type'] == 'box' for a, b, c, d in [component['bbox']]]
    pins = [dict(member=cid+'.'+key.removeprefix('pin_'),
                 point=[pin['point']['x'], height-pin['point']['y']])
            for cid, group in doc['pins'].items() if doc['components'][cid]['type'] == 'box'
            for key, pin in group.items()]
    return pins, boxes


def review(rgb, proposal, pins, recognize, max_candidates=128):
    rows = proposal['candidates']
    if len(rows) > max_candidates:
        raise ValueError('Bare label recognition budget exceeded')
    jobs = []
    for row in rows:
        a, b, c, d = row['bbox']
        patch = rgb[max(0, math.floor(b)):min(len(rgb), math.ceil(d)),
                    max(0, math.floor(a)):min(rgb.shape[1], math.ceil(c))].copy()
        colours = patch.astype(np.int16)
        green = ((colours[:, :, 1] > colours[:, :, 0]+25) &
                 (colours[:, :, 1] > colours[:, :, 2]+15))
        patch[green] = 255
        patch = cv2.copyMakeBorder(patch, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
    readings = recognize(jobs) if jobs else []
    if len(readings) != len(jobs):
        raise ValueError('Bare label recognition count mismatch')
    reviewed = []
    for index, row in enumerate(rows):
        first, second = readings[2*index:2*index+2]
        eligible = (row['raw_text'] if first.get('text') == second.get('text') == row['raw_text']
                    and min(first.get('score', 0), second.get('score', 0)) >= .9 else None)
        reviewed.append(dict(row, readings=[first, second], eligible_label=eligible))
    return dict(candidates=reviewed, reviewed=attach(rgb, reviewed, pins),
                recognition_recheck_pending=False, prediction_modified=False,
                networks_modified=False, source_reference_used=False)


