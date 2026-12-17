"""Observe crossed neutral capacitor plates; no DNP semantics or net mutation."""
import cv2
import numpy as np
import copy
import math
import re

from .power import _red_mask


def relocate_marked_capacitors(detections, texts, rgb, ocr):
    """Relocate existing nonpolar capacitors only; preserve their identities."""
    from .closed_connector_recovery import _views
    report = {'updated': [], 'rejected': [], 'transaction_aborted': False}
    proposals = inspect_marked_neutral_capacitors(rgb)
    if proposals.get('budget_exceeded'):
        return detections, dict(report, budget_exceeded=True)
    result = copy.deepcopy(detections)
    try:
        for geometry in proposals['candidates']:
            a, b, c, d = geometry['plate_bbox']
            references = [t for t in texts if re.fullmatch(r'C[0-9]{1,4}', t['text']) and .98 <= t.get('score', 0) <= 1
                and math.hypot(max(0, a-t['bbox'][2], t['bbox'][0]-c), max(0, b-t['bbox'][3], t['bbox'][1]-d)) <= 30]
            if len(references) != 1:
                continue
            anchor = references[0]
            cid = anchor['text']
            existing = [p for p in result if p.get('designator') == cid]
            if len(existing) != 1 or existing[0]['type'] != 'c' or len(existing[0].get('pins', [])) != 2:
                continue
            item = existing[0]
            box = geometry['marker_bbox']
            if any(p.get('designator') != cid and min(box[2], p['bbox'][2]) > max(box[0], p['bbox'][0])
                   and min(box[3], p['bbox'][3]) > max(box[1], p['bbox'][1]) for p in result):
                report['rejected'].append({'reference': cid, 'reason': 'new_region_already_owned'})
                continue
            axis = geometry['axis']
            delta = np.asarray(item['pins'][1]['point'])-item['pins'][0]['point']
            if abs(delta[axis]) <= abs(delta[1-axis]):
                report['rejected'].append({'reference': cid, 'reason': 'unresolved_terminal_order'})
                continue
            x, y, z, w = anchor['bbox']
            x, y = max(0, math.floor(x)-2), max(0, math.floor(y)-2)
            z, w = min(rgb.shape[1], math.ceil(z)+2), min(rgb.shape[0], math.ceil(w)+2)
            reads = ocr.recognize_symbol_views(_views(rgb[y:w, x:z]))
            if len(reads) != 2:
                raise ValueError('Marked capacitor OCR count differs')
            if any(r.get('text') != cid or not .9 <= r.get('score', 0) <= 1 for r in reads):
                report['rejected'].append({'reference': cid, 'reason': 'reference_ocr_conflict'})
                continue
            ordered = sorted(item['pins'], key=lambda p: p['point'][axis])
            contacts = sorted(geometry['green_contacts'], key=lambda p: p[axis])
            for pin, point in zip(ordered, contacts):
                pin['point'] = list(point)
            item.update(bbox=list(geometry['plate_bbox']), output_bbox=list(geometry['plate_bbox']),
                        wire_bbox=list(geometry['marker_bbox']),
                        centre=[(a+c)/2, (b+d)/2], text_anchor=copy.deepcopy(anchor),
                        marked_neutral_plate_evidence=geometry, marked_neutral_ocr_evidence=reads)
            report['updated'].append(cid)
    except Exception as error:
        return detections, dict(report, updated=[], transaction_aborted=True, error_type=type(error).__name__)
    return result, report


def inspect_marked_neutral_capacitors(rgb):
    red = _red_mask(rgb).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    crosses = []
    for identity, (x, y, w, h, area) in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, (x, y, w, h, area))
        if not 16 <= min(w, h) <= max(w, h) <= 100 or not .8 <= w/h <= 1.25 or not .08 <= area/(w*h) <= .6:
            continue
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == identity)
        u, v = xx/(w-1), yy/(h-1)
        on_diagonals = np.minimum(abs(u-v), abs(u+v-1)) <= .12
        if on_diagonals.mean() < .9 or any((((u < .5) == a) & ((v < .5) == b)).sum() < area*.08 for a in (False, True) for b in (False, True)):
            continue
        crosses.append([x, y, x+w, y+h])
    if len(crosses) > 64:
        return {'candidates': [], 'budget_exceeded': True, 'prediction_modified': False}
    rows = []
    for marker in crosses:
        x, y, z, w = marker
        left, top = max(0, x-45), max(0, y-45)
        right, bottom = min(rgb.shape[1], z+45), min(rgb.shape[0], w+45)
        crop = rgb[top:bottom, left:right]
        matches = []
        for rotate in (False, True):
            view = np.rot90(crop).copy() if rotate else crop
            corners = [[x-left, y-top], [z-left-1, w-top-1]]
            if rotate:
                corners = [[yy, crop.shape[1]-1-xx] for xx, yy in corners]
            a, b = np.min(corners, axis=0)
            c, d = np.max(corners, axis=0)+1
            pixels = view.astype(np.int16)
            gray = (pixels.max(axis=2)-pixels.min(axis=2) <= 20) & (pixels.max(axis=2) < 220) & (pixels.min(axis=2) >= 60)
            green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
            columns = []
            for xx in range(a+round(.2*(c-a)), c-round(.2*(c-a))):
                ys = np.flatnonzero(gray[b:d, xx])+b
                if (len(ys) >= max(6, .25*(d-b)) and ys[-1]-ys[0] >= .65*(d-b)
                        and sum(ys < (b+d)/2-3) >= 4 and sum(ys > (b+d)/2+3) >= 4):
                    if columns and xx == columns[-1][-1]+1:
                        columns[-1].append(xx)
                    else:
                        columns.append([xx])
            if len(columns) != 2 or any(len(col) > max(4, .12*(c-a)) for col in columns):
                continue
            centers = [float(np.mean(col)) for col in columns]
            if not 5 <= centers[1]-centers[0] <= .5*(c-a) or not centers[0] < (a+c-1)/2 < centers[1]:
                continue
            ys = [np.flatnonzero(gray[b:d, col].any(axis=1))+b for col in columns]
            if abs(ys[0][0]-ys[1][0]) > 3 or abs(ys[0][-1]-ys[1][-1]) > 3:
                continue
            def ray(xx, yy, direction):
                length = 0
                for step in range(81):
                    px = xx+step*direction
                    if not 0 <= px < view.shape[1]:
                        return None
                    if green[yy, px]:
                        return [px, yy] if length >= 4 else None
                    if not gray[yy, px]:
                        return None
                    length += 1
                return None
            paths = []
            for yy in range(round((b+d-1)/2)-3, round((b+d-1)/2)+4):
                p = ray(columns[0][0]-1, yy, -1)
                q = ray(columns[1][-1]+1, yy, 1)
                if p is not None and q is not None:
                    paths.append((p, q))
            if not paths or max(p[0][1] for p in paths)-min(p[0][1] for p in paths) > 2:
                continue
            def original(point):
                xx, yy = point
                if rotate:
                    xx, yy = crop.shape[1]-1-yy, xx
                return [float(xx+left), float(yy+top)]
            contact_pair = np.mean(np.asarray(paths, dtype=float), axis=0)
            local = [[columns[0][0], min(ys[0][0], ys[1][0])],
                     [columns[1][-1], max(ys[0][-1], ys[1][-1])]]
            points = np.asarray([original(p) for p in local])
            box = [float(points[:, 0].min()), float(points[:, 1].min()),
                   float(points[:, 0].max()+1), float(points[:, 1].max()+1)]
            matches.append({'marker_bbox': marker, 'plate_bbox': box, 'axis': int(rotate),
                            'green_contacts': [original(p) for p in contact_pair],
                            'identity_resolved': False, 'network_mutation_authorized': False})
        if len(matches) == 1:
            rows.append(matches[0])
    return {'candidates': rows, 'cross_candidates': len(crosses), 'prediction_modified': False,
            'network_mutation_authorized': False}
