"""Recover triangular ICs only from complete reread and library-matched pins."""
import copy
import re

import cv2

from .closed_connector_recovery import _views
from .connector_library_match import match_observed_contacts
from .pin_bank_numbers import agreed_number
from .triangle_enclosures import find_triangle_enclosures
from .triangle_multilead_geometry import measure_triangle_contacts, number_patches
from .triangle_symbol_library import load_triangle_template


def recover_triangle_ics(detections, rgb, ocr, library_path):
    template = load_triangle_template(library_path)
    report = {'added': [], 'rejected': [], 'transaction_aborted': False}
    enclosures = find_triangle_enclosures(rgb)
    if len(enclosures) > 16:
        return detections, dict(report, budget_exceeded=True)
    additions = []
    used_contacts = 0
    try:
        for enclosure in enclosures:
            geometry = measure_triangle_contacts(rgb, enclosure)
            if geometry is None or len(geometry['contacts']) != len(template['pins']):
                continue
            used_contacts += len(geometry['contacts'])
            if used_contacts > 128:
                raise ValueError('Triangle contact budget exceeded')
            a, b, c, d = enclosure['interior_bbox']
            box = [max(0, a-2), max(0, b-2), min(rgb.shape[1], c+2), min(rgb.shape[0], d+2)]
            if any(min(box[2], p['bbox'][2]) > max(box[0], p['bbox'][0]) and
                   min(box[3], p['bbox'][3]) > max(box[1], p['bbox'][1]) for p in detections+additions):
                continue
            x, y, z, w = max(0, a-60), max(0, b-90), min(rgb.shape[1], c+180), min(rgb.shape[0], b+25)
            headers = [ocr._read(cv2.resize(rgb[y:w, x:z], None, fx=3, fy=3, interpolation=mode))
                       for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST)]
            references = [{t['text'] for t in view if .9 <= t.get('score', 0) <= 1
                           and re.fullmatch(r'U[0-9]{1,4}', t['text'])} for view in headers]
            if len(references[0]) != 1 or references[0] != references[1]:
                continue
            cid = next(iter(references[0]))
            if cid in {p.get('designator') for p in detections+additions}:
                continue
            if any(sum(t['text'] == template['model'] and .9 <= t.get('score', 0) <= 1 for t in view) != 1 for view in headers):
                report['rejected'].append({'reference': cid, 'reason': 'model_conflict'})
                continue
            patches = number_patches(rgb, geometry)
            jobs = [view for patch in patches for view in _views(patch['patch'], (0, 1, 2, 3))]
            readings = ocr.recognize_symbol_views(jobs)
            if len(readings) != len(patches)*8:
                raise ValueError('Triangle numeral OCR count differs')
            contacts = []
            for i, patch in enumerate(patches):
                choices = {number for turn in range(4) if (number := agreed_number(readings[i*8+turn*2:i*8+turn*2+2])) is not None}
                if len(choices) != 1:
                    contacts = []
                    break
                contacts.append({'number': next(iter(choices)), 'point': patch['contact']['point']})
            if len(contacts) != len(template['pins']):
                report['rejected'].append({'reference': cid, 'reason': 'incomplete_or_conflicting_visible_numbers'})
                continue
            match = match_observed_contacts(contacts, [template])
            if not match['accepted']:
                report['rejected'].append({'reference': cid, 'reason': match['reason']})
                continue
            anchor = next(t for t in headers[0] if t['text'] == cid)
            ta, tb, tc, td = anchor['bbox']
            additions.append({'designator': cid, 'type': 'box', 'name': template['model'], 'value': None,
                'bbox': box, 'centre': [(box[0]+box[2])/2, (box[1]+box[3])/2], 'orientation': 'box',
                'score': .9, 'text_anchor': {'text': cid, 'score': anchor['score'],
                    'bbox': [x+ta/3, y+tb/3, x+tc/3, y+td/3]}, 'pins': match['pins'],
                'triangle_image_evidence': geometry, 'triangle_library_evidence': match})
    except Exception as error:
        return detections, dict(report, transaction_aborted=True, error_type=type(error).__name__)
    report['added'] = [p['designator'] for p in additions]
    return copy.deepcopy(detections)+additions, report
