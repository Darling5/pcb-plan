"""Recover exclusively owned, reread small hollow diodes from image evidence."""
import copy
import math
import re
import json
from pathlib import Path

from .axial_symbol_evidence import inventory_axial_symbols
from .closed_connector_recovery import _views
from .split_hollow_diode import measure_split_hollow_diode, propose_visible_owners


def load_named_diode_models(path):
    record = json.loads(Path(path).read_text())
    models = record.get('models')
    if record.get('origin') != 'manufacturer_pin_facts' or not isinstance(models, dict) or not 1 <= len(models) <= 64:
        raise ValueError('Independent named diode facts required')
    if any(not re.fullmatch(r'[A-Z][A-Z0-9_-]{2,31}', name) or
           facts.get('pins') != {'1': 'K', '2': 'A'} or facts.get('type') != 'schottky' or
           not isinstance(facts.get('source_url'), str) or not facts['source_url'].startswith('https://')
           for name, facts in models.items()):
        raise ValueError('Unsupported named diode facts')
    return models


def recover_split_hollow_diodes(detections, texts, rgb, ocr, *, allow_terminal_hooks=False, named_models=None):
    report = {'added': [], 'updated': [], 'rejected': [], 'transaction_aborted': False}
    inventory = inventory_axial_symbols(rgb, allow_color_transition=True)
    if inventory['budget_exceeded']:
        return detections, dict(report, budget_exceeded=True)
    geometries = [g for a in inventory['candidates'] if (g := measure_split_hollow_diode(
        rgb, a, allow_terminal_hooks=allow_terminal_hooks)) is not None]
    plans = propose_visible_owners(texts, geometries)
    if len(plans) > 32:
        return detections, dict(report, budget_exceeded=True)
    result = copy.deepcopy(detections)
    try:
        for plan in plans:
            cid = plan['reference']
            geometry = geometries[plan['geometry_index']]
            box = geometry['body_bbox']
            existing = [p for p in result if p.get('designator') == cid]
            if len(existing) > 1 or existing and existing[0]['type'] != 'd':
                report['rejected'].append({'reference': cid, 'reason': 'identity_conflict'})
                continue
            if any(p.get('designator') != cid and min(box[2], p['bbox'][2]) > max(box[0], p['bbox'][0])
                   and min(box[3], p['bbox'][3]) > max(box[1], p['bbox'][1]) for p in result):
                report['rejected'].append({'reference': cid, 'reason': 'body_already_owned'})
                continue
            anchor = plan['anchor']
            center = lambda b: [(b[0]+b[2])/2, (b[1]+b[3])/2]
            values = [t for t in texts if isinstance(t.get('text'), str)
                      and (re.fullmatch(r'[0-9]+(?:[.,][0-9]+)?[munpkMGT]?V', t['text'])
                           or named_models and t['text'] in named_models and existing
                           and existing[0].get('name') == t['text'])
                      and .98 <= t.get('score', 0) <= 1
                      and math.dist(center(t['bbox']), center(anchor['bbox'])) <= 45
                      and math.dist(center(t['bbox']), center(box)) <= 90]
            if len(values) != 1:
                report['rejected'].append({'reference': cid, 'reason': 'ambiguous_literal_value'})
                continue
            jobs = []
            for text in (anchor, values[0]):
                a, b, c, d = text['bbox']
                a, b = max(0, math.floor(a)-2), max(0, math.floor(b)-2)
                c, d = min(rgb.shape[1], math.ceil(c)+2), min(rgb.shape[0], math.ceil(d)+2)
                if not a < c or not b < d:
                    raise ValueError('Empty diode label crop')
                jobs.extend(_views(rgb[b:d, a:c]))
            reads = ocr.recognize_symbol_views(jobs)
            expected = [cid, cid, values[0]['text'], values[0]['text']]
            if len(reads) != 4:
                raise ValueError('Diode OCR reading count')
            if any(r.get('text') != word or not isinstance(r.get('score'), (int, float))
                   or not .9 <= r['score'] <= 1 for r, word in zip(reads, expected)):
                report['rejected'].append({'reference': cid, 'reason': 'literal_ocr_conflict', 'readings': reads})
                continue
            if existing and existing[0].get('name') not in (None, '', values[0]['text']):
                report['rejected'].append({'reference': cid, 'reason': 'existing_name_conflict'})
                continue
            item = copy.deepcopy(existing[0]) if existing else {}
            item.update(designator=cid, type='d', name=values[0]['text'], value=None,
                bbox=list(box), centre=center(box), orientation='h' if geometry['axis'] == 0 else 'v',
                score=min(r['score'] for r in reads), text_anchor=copy.deepcopy(anchor),
                pins=[{'number': '1', 'name': 'K', 'point': geometry['cathode_contact']},
                      {'number': '2', 'name': 'A', 'point': geometry['anode_contact']}],
                split_hollow_image_evidence=geometry, split_hollow_ocr_evidence=reads)
            if existing:
                result[result.index(existing[0])] = item
                report['updated'].append(cid)
            else:
                result.append(item)
                report['added'].append(cid)
    except Exception as error:
        return detections, dict(report, added=[], updated=[], transaction_aborted=True, error_type=type(error).__name__)
    return result, report
