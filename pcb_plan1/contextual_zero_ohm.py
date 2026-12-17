"""Interpret O/0 only inside a uniquely owned, measured resistor value field.

The global text stream and resistance grammar remain unchanged. Source words
must be independently re-read; this stage changes only an empty value field.
"""
import copy
import math
import re
from collections import Counter

from .caption_row_geometry import measured_caption_row
from .joint_caption_roles import source_word_views
from .resistor_contact_geometry import rectangular_resistor_contacts
from .segment import _gap, _numeric_resistor_owner


def zero_ohm_token(text):
    return '0R' if isinstance(text, str) and text.strip().upper() in ('0R', 'OR') else None


def _agree(readings, expected, normalizer):
    return (len(readings) == 2 and all(isinstance(r, dict)
            and type(r.get('score')) in (int, float) and math.isfinite(r['score'])
            and .95 <= r['score'] <= 1 and normalizer(r.get('text')) == expected for r in readings))


def _owns_value(item, word, context):
    if _numeric_resistor_owner(item, word, context):
        return True
    # A second common layout puts the reference and value on opposite sides
    # of a horizontal resistor. Require the same observed caption baseline,
    # rather than borrowing the next resistor's row in a dense array.
    r=item['text_anchor']['bbox'];v=word['bbox'];b=item['bbox']
    font=max(r[3]-r[1],v[3]-v[1])
    if b[2]-b[0] <= b[3]-b[1] or not (
            r[0]>=b[2] and v[2]<=b[0] or v[0]>=b[2] and r[2]<=b[0]):
        return False
    if abs((r[1]+r[3]-v[1]-v[3])/2) > .5*font:
        return False
    if any(abs((w[1]+w[3]-b[1]-b[3])/2)>max(font,b[3]-b[1]) for w in (r,v)):
        return False
    if _gap(r,b)>3*font or _gap(v,b)>3*font:
        return False
    for other in context:
        if _gap(other['bbox'],v)==0:
            return False
        if other is not item:
            anchor=(other.get('text_anchor') or {}).get('bbox')
            if anchor is not None and _gap(anchor,v)==0:
                return False
    return True


def recover_contextual_zero_ohm(detections, rgb, texts, reader, *, max_components=32,
                               measured_body_ownership=False):
    if type(measured_body_ownership) is not bool:
        raise ValueError('Measured resistor body ownership requires boolean opt-in')
    if type(max_components) is not int or not 1 <= max_components <= 64:
        raise ValueError('Bounded zero-ohm review budget required')
    report = dict(updates=[], rejected=[], deferred=[], views=0,
                  geometry_or_network_changes=False)
    if not callable(reader):
        return report
    counts = Counter(d.get('designator') for d in detections)
    words = []
    for word in texts:
        if zero_ohm_token(word.get('text')) is None:
            continue
        score = word.get('score')
        if type(score) not in (int, float) or not math.isfinite(score) or not .9 <= score <= 1:
            continue
        row = measured_caption_row(rgb, word)
        if row is not None and not any(row['bbox'] == t['bbox'] for t in words):
            words.append(row)
    plans = []
    for item in detections:
        cid = item.get('designator')
        if (item.get('type') != 'r' or item.get('value') not in (None, '')
                or not isinstance(cid, str) or not re.fullmatch(r'R[0-9]+[A-Z]?', cid)
                or counts[cid] != 1):
            continue
        anchor = item.get('text_anchor') or {}
        if anchor.get('text', '').strip().upper() != cid:
            continue
        score = anchor.get('score')
        if type(score) not in (int, float) or not math.isfinite(score) or not .9 <= score <= 1:
            continue
        ref = measured_caption_row(rgb, anchor)
        if ref is None or ref['measured_word_extent']['ink_family'] not in ('teal', 'achromatic'):
            continue
        box = item['bbox'];cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        radius = 2*max(box[2]-box[0], box[3]-box[1])
        geometry = rectangular_resistor_contacts(rgb, [cx, cy],
                        [cx-radius, cy-radius, cx+radius, cy+radius], observed_body_walls=True)
        if geometry is None:
            continue
        if measured_body_ownership:
            # Detector boxes are proposals, often nominal footprints. The
            # unique source rectangle enclosing this proposal's centre and
            # its two observed conductor contacts defines the value field.
            # Never relax a pixel-error cutoff to match a particular sheet.
            if (box[2]-box[0] > box[3]-box[1]) != (geometry['orientation']=='h'):
                continue
        elif max(abs(a-b) for a,b in zip(geometry['body_bbox'], box)) > 3:
            continue
        if any(other is not item and _gap(geometry['body_bbox'], other['bbox']) == 0
               for other in detections):
            continue
        ownership_box=geometry['body_bbox'] if measured_body_ownership else box
        owned = dict(item, text_anchor=ref,bbox=ownership_box)
        # Geometry-only power candidates legitimately have text_anchor=None.
        # The shared text-role helper expects an anchor mapping; normalize
        # only this read-only context, preserving the actual detection record.
        context = [owned if d is item else dict(d,text_anchor=d.get('text_anchor') or {})
                   for d in detections]
        eligible = [w for w in words if _owns_value(owned, w, context)
                    and _gap(w['bbox'], ownership_box) <= 3*(ref['bbox'][3]-ref['bbox'][1])]
        if len(eligible) != 1:
            if eligible: report['rejected'].append(dict(component=cid, reason='competing_value_words'))
            continue
        word = eligible[0]
        ref_views, value_views = source_word_views(rgb, ref), source_word_views(rgb, word)
        if ref_views is None or value_views is None:
            report['rejected'].append(dict(component=cid, reason='clipped_source_word'))
            continue
        plans.append(dict(item=item, reference=ref, word=word, geometry=geometry,
                          jobs=ref_views+value_views))
    claims = Counter(tuple(p['word']['bbox']) for p in plans)
    work = []
    for p in plans:
        if claims[tuple(p['word']['bbox'])] != 1:
            report['rejected'].append(dict(component=p['item']['designator'], reason='shared_value_owner'))
        elif len(work) >= max_components:
            report['deferred'].append(dict(component=p['item']['designator'], reason='review_budget'))
        else:
            work.append(p)
    jobs = [job for p in work for job in p['jobs']]
    if not jobs: return report
    try:
        reads = []
        for start in range(0, len(jobs), 64):
            part = reader(jobs[start:start+64])
            if not isinstance(part, list) or len(part) != len(jobs[start:start+64]):
                raise ValueError('Zero-ohm source review count mismatch')
            reads.extend(part)
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        report['rejected'].append(dict(reason='reader_failure', error_type=type(error).__name__))
        return report
    report['views'] = len(jobs)
    for i, p in enumerate(work):
        reference_reads, value_reads = reads[4*i:4*i+2], reads[4*i+2:4*i+4]
        cid = p['item']['designator']
        if not (_agree(reference_reads, cid, lambda s: s.strip().upper() if isinstance(s, str) else None)
                and _agree(value_reads, '0R', zero_ohm_token)):
            report['rejected'].append(dict(component=cid, reason='source_words_not_confirmed',
                reference_readings=reference_reads, value_readings=value_reads))
            continue
        p['item']['value'] = '0R'
        report['updates'].append(dict(component=cid, value='0R', source_text=p['word']['text'],
            reference_bbox=p['reference']['bbox'], value_bbox=p['word']['bbox'],
            reference_readings=copy.deepcopy(reference_reads), value_readings=copy.deepcopy(value_reads),
            evidence=p['geometry'], interpretation='zero_ohm_in_measured_resistor_value_field'))
    return report
