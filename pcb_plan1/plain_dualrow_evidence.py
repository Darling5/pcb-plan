"""Validate plain dual-row image evidence and optionally recover its contacts."""
import math
import re


def recover_plain_dualrow_connectors(detections, rgb, ocr, library_path=None):
    """Recover only individually read contacts; unknown pin names stay empty."""
    import copy
    import cv2
    import numpy as np
    from .closed_connector_recovery import _views
    from .power import _red_mask
    from .unanchored_boxes import discover_unanchored_boxes

    report = {'added': [], 'rejected': [], 'transaction_aborted': False}
    proposals = [p for p in discover_unanchored_boxes(rgb, detections, min_side=40)['proposals']
                 if len(p['complete_leads']['left']) == len(p['complete_leads']['right']) >= 3
                 and not p['complete_leads']['top'] and not p['complete_leads']['bottom']]
    if len(proposals) > 8 or sum(len(p['complete_leads']['left'])*2 for p in proposals) > 128:
        return detections, dict(report, budget_exceeded=True)
    additions = []
    try:
        for proposal in proposals:
            a, b, c, d = proposal['bbox']
            x, y = max(0, math.floor(a)-80), max(0, math.floor(b)-72)
            z, w = min(rgb.shape[1], math.ceil(c)+80), math.floor(b)
            if not x < z or not y < w:
                continue
            header = [ocr._read(cv2.resize(rgb[y:w, x:z], None, fx=3, fy=3, interpolation=m))
                      for m in (cv2.INTER_CUBIC, cv2.INTER_NEAREST)]
            contacts, jobs = [], []
            for side in ('left', 'right'):
                points = proposal['complete_leads'][side]
                pitch = float(np.median(np.diff([p[1] for p in points])))
                if not 8 <= pitch <= 64:
                    raise ValueError('Unsupported number crop pitch')
                for xx, yy in points:
                    lo, hi = (round(xx), round(a)-2) if side == 'left' else (round(c)+2, round(xx)+1)
                    up, down = round(yy-.85*pitch), round(yy)-1
                    if not 0 <= lo < hi <= rgb.shape[1] or not 0 <= up < down <= rgb.shape[0]:
                        raise ValueError('Truncated number crop')
                    patch = rgb[up:down, lo:hi].copy()
                    patch[~_red_mask(patch)] = 255
                    contacts.append({'side': side, 'point': list([xx, yy])})
                    jobs.extend(_views(patch))
            reads = ocr.recognize_symbol_views(jobs)
            if len(reads) != len(contacts)*2:
                raise ValueError('Incomplete numeric readings')
            for i, contact in enumerate(contacts):
                contact['readings'] = reads[i*2:i*2+2]
            accepted = validate_observation({'geometry': proposal, 'contacts': contacts, 'header_readings': header})
            if not accepted['accepted']:
                report['rejected'].append(accepted)
                continue
            cid = accepted['reference']
            if cid in {p.get('designator') for p in detections+additions}:
                report['rejected'].append({'reference': cid, 'reason': 'existing_identity'})
                continue
            # Require a second, literal exterior label; no part-number lookup or guessed name.
            models = []
            for view in header:
                labels = [t['text'] for t in view if .9 <= t.get('score', 0) <= 1
                          and t['text'] != cid and re.fullmatch(r'[A-Za-z][A-Za-z0-9_+./-]{1,63}', t['text'])
                          and a <= x+(t['bbox'][0]+t['bbox'][2])/6 <= c
                          and y+t['bbox'][3]/3 < b]
                models.append(labels)
            if len(models[0]) != 1 or models[0] != models[1]:
                report['rejected'].append({'reference': cid, 'reason': 'exterior_label_conflict'})
                continue
            pins = [dict(p, name='') for p in accepted['pins']]
            matched = None
            if library_path is not None:
                from .plain_connector_library import load_plain_templates
                from .connector_library_match import match_observed_contacts
                matched = match_observed_contacts(accepted['pins'], load_plain_templates(library_path, len(pins)))
                if not matched['accepted']:
                    report['rejected'].append({'reference': cid, 'reason': matched['reason']})
                    continue
                pins = matched['pins']
            additions.append({'designator': cid, 'type': 'box', 'name': models[0][0], 'value': None,
                'bbox': list(proposal['bbox']), 'centre': [(a+c)/2, (b+d)/2], 'orientation': 'box',
                'score': .9, 'text_anchor': {'text': cid, 'bbox': [x, y, z, w], 'score': .9},
                'pins': pins, 'plain_dualrow_image_evidence': True,
                'plain_dualrow_library_match': matched})
    except Exception as error:
        return detections, dict(report, transaction_aborted=True, error_type=type(error).__name__)
    report['added'] = [p['designator'] for p in additions]
    return copy.deepcopy(detections)+additions, report


def validate_observation(row):
    """Return a bounded image-derived proposal, or an explicit rejection."""
    def reject(reason):
        return {'accepted': False, 'reason': reason}

    try:
        geometry = row['geometry']
        box = geometry['bbox']
        if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            return reject('invalid_body')
        a, b, c, d = box
        if not a < c or not b < d:
            return reject('invalid_body')
        coverage = geometry['red_edge_coverage']
        if not isinstance(coverage, (int, float)) or not math.isfinite(coverage) or not .98 <= coverage <= 1:
            return reject('incomplete_body')
        leads = geometry['complete_leads']
        if leads['top'] or leads['bottom']:
            return reject('additional_lead_bank')
        count = len(leads['left'])
        if not 3 <= count <= 32 or len(leads['right']) != count:
            return reject('unequal_or_unbounded_banks')
        reference_sets = []
        for view in row['header_readings']:
            reference_sets.append({w['text'] for w in view if
                isinstance(w.get('score'), (int, float)) and .9 <= w['score'] <= 1
                and isinstance(w.get('text'), str) and re.fullmatch(r'J[0-9]{1,4}', w['text'])})
        if len(reference_sets) != 2 or len(reference_sets[0]) != 1 or reference_sets[0] != reference_sets[1]:
            return reject('reference_conflict')
        reference = next(iter(reference_sets[0]))
        contacts = row['contacts']
        if len(contacts) != count * 2:
            return reject('missing_contacts')
        numbers = []
        for side in ('left', 'right'):
            points = leads[side]
            if any(len(p) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in points):
                return reject('invalid_contact_geometry')
            ys = [p[1] for p in points]
            gaps = [y-x for x, y in zip(ys, ys[1:])]
            pitch = sum(gaps) / len(gaps)
            if not 8 <= pitch <= 64 or max(abs(g-pitch) for g in gaps) > 1.5:
                return reject('irregular_bank')
            if max(p[0] for p in points)-min(p[0] for p in points) > 1.5:
                return reject('irregular_bank')
            if any(not b <= y <= d for y in ys) or any(not (p[0] < a if side == 'left' else p[0] > c) for p in points):
                return reject('contact_outside_bank')
            observed = [x for x in contacts if x['side'] == side]
            if len(observed) != count or [x['point'] for x in observed] != points:
                return reject('contact_association_conflict')
            for contact in observed:
                readings = contact['readings']
                if len(readings) != 2:
                    return reject('missing_number_reading')
                tokens = []
                for reading in readings:
                    token, score = reading.get('text'), reading.get('score')
                    if not isinstance(token, str) or not re.fullmatch(r'[1-9][0-9]{0,3}', token):
                        return reject('invalid_number')
                    if not isinstance(score, (int, float)) or not math.isfinite(score) or not .9 <= score <= 1:
                        return reject('uncertain_number')
                    tokens.append(token)
                if tokens[0] != tokens[1]:
                    return reject('number_conflict')
                numbers.append(tokens[0])
        if len(set(numbers)) != len(numbers):
            return reject('duplicate_number')
        if any(abs(x[1]-y[1]) > 1.5 for x, y in zip(leads['left'], leads['right'])):
            return reject('unaligned_banks')
        return {'accepted': True, 'reference': reference, 'bbox': list(box),
                'pins': [{'number': number, 'point': list(point)} for number, point in
                         zip(numbers, leads['left'] + leads['right'])],
                'classification': 'plain_dualrow_proposal', 'emitted': False}
    except (KeyError, TypeError, ValueError, IndexError):
        return reject('malformed_observation')
