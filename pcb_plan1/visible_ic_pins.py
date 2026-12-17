"""Recover unlisted IC pins from independently visible numbers, names and red stubs."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import math
import re

import numpy as np

from .power import _red_mask

NUMBER = re.compile(r"(?:[0-9]{1,3}|[A-Za-z]{1,2}[0-9]{1,3})")
LABEL = re.compile(r"[A-Za-z0-9_./~{}+()\-]+")


def measured_pin_crop_padding(red, box):
    a, b, c, d = box
    lengths = [abs(x-(bounds[0] if side == 'left' else bounds[2]))
               for mask, bounds in ((red, [a, b, c, d]), (red.T, [b, a, d, c]))
               for side in ('left', 'right')
               for x, _ in _horizontal_leads(mask, bounds, side, require_complete=True)]
    return min(96, max(32, int(np.ceil(max(lengths)))+8)) if lengths else 32


def credible_reference_position(box, anchor, *, allow_lateral=False):
    if anchor is None:
        return False
    x1, y1, x2, y2 = box
    a, b, c, d = anchor
    cy = (b+d)/2
    if not y1 <= cy <= y2:
        return True
    # A side label must be wholly outside, close, and aligned with the body.
    if not allow_lateral or d <= b or c <= a:
        return False
    gap = x1-c if c < x1 else a-x2 if a > x2 else -1
    return 2 <= gap <= max(24, 4*(d-b)) and y1 <= b < d <= y2


def _horizontal_leads(red, box, side, reach=60, *, require_complete=False):
    edge = round(box[0] if side == "left" else box[2])
    start, stop = ((max(0, edge - reach), min(red.shape[1], edge)) if side == "left" else
                   (max(0, edge + 1), min(red.shape[1], edge + reach + 1)))
    if stop <= start:
        return []
    rows = []
    for y in range(max(0, round(box[1]) + 4), min(red.shape[0], round(box[3]) - 3)):
        xs = np.flatnonzero(red[y, start:stop]) + start
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        runs = [run for run in runs if len(run) >= 8 and
                (edge - run[-1] <= 3 if side == "left" else run[0] - edge <= 3)]
        if runs:
            run = max(runs, key=len)
            rows.append((y, len(run), int(run[0]), int(run[-1])))
    bands = []
    for row in rows:
        if not bands or row[0] > bands[-1][-1][0] + 1:
            bands.append([])
        bands[-1].append(row)
    result = []
    for band in bands:
        if len(band) > 6:
            continue
        if require_complete and any((row[2] == start if side == "left" else row[3] == stop - 1)
                                    for row in band):
            continue
        strength = max(row[1] for row in band)
        supported = [row for row in band if row[1] >= strength - 1]
        y = float(np.median([row[0] for row in supported]))
        x = float(min(row[2] for row in supported) if side == "left" else
                  max(row[3] for row in supported))
        result.append((x, y))
    return result


def _pick_unique(candidates):
    candidates = sorted(candidates, key=lambda row: row[0])
    if not candidates or len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 2:
        return None
    return candidates[0][1]


def _overlined_name(token, bbox, dark):
    if dark is None or token.startswith("~"):
        return token
    a, b, c, d = bbox
    left, right = max(0, int(np.floor(a))), min(dark.shape[1], int(np.ceil(c)))
    width = right - left
    if width < 8:
        return token
    for y in range(max(0, int(np.floor(b)) - 3), min(dark.shape[0] - 2, int(b + (d - b) * .3) + 1)):
        xs = np.flatnonzero(dark[y, left:right])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        if max((len(run) for run in runs), default=0) < .75 * width:
            continue
        if dark[y, max(0, left - 3):left].any() or dark[y, right:min(dark.shape[1], right + 3)].any():
            continue
        # A detached overbar, not a letter crossbar or the box outline.
        if dark[y + 1, left:right].sum() > .1 * width:
            continue
        below = dark[y + 2:min(dark.shape[0], int(np.ceil(d))), left:right]
        if below.sum() >= max(6, width * .3):
            return "~{" + token + "}"
    return token


def explicit_numbered_pins(item, texts, red, label_ink=None, numeric_names=False,
                           measured_name_insets=False, trace=None, name_edge_bands=None,
                           require_complete_numbers=False):
    """Never infer missing numbers from sequence, package ordering or another source."""
    if trace is not None and not isinstance(trace, dict):
        raise ValueError('Pin association trace must be a dictionary')
    candidates = []
    slot_trace = []
    body_inset = 0
    if measured_name_insets:
        a, b, c, d = item['bbox']
        lengths = [abs(x-(bounds[0] if side == 'left' else bounds[2]))
                   for mask, bounds in ((red, [a, b, c, d]), (red.T, [b, a, d, c]))
                   for side in ('left', 'right')
                   for x, _ in _horizontal_leads(mask, bounds, side, require_complete=True)]
        if len(lengths) >= 3:
            body_inset = .6*float(np.median(lengths))
    for vertical in (False, True):
        x1, y1, x2, y2 = item["bbox"]
        box = [y1, x1, y2, x2] if vertical else [x1, y1, x2, y2]
        mask = red.T if vertical else red
        projected = []
        for text_index, text in enumerate(texts):
            if text.get("score", 0) < .8:
                continue
            a, b, c, d = text["bbox"]
            token = str(text.get("text", "")).strip()
            if re.search(r"[A-Za-z]", token):
                token = _overlined_name(token, text["bbox"], label_ink)
            projected.append((token,
                              [b, a, d, c] if vertical else [a, b, c, d], text_index))
        for side in ("left", "right"):
            edge = box[0] if side == "left" else box[2]
            leads = _horizontal_leads(mask, box, side)
            inset = body_inset
            labels, numbers = [], []
            for token, (a, b, c, d), text_index in projected:
                cx, cy = (a + c) / 2, (b + d) / 2
                if not box[1] <= cy <= box[3]:
                    continue
                inside = edge <= cx <= (box[0] + box[2]) / 2 if side == "left" else (
                    (box[0] + box[2]) / 2 <= cx <= edge)
                near_edge = abs((a if side == "left" else c) - edge) <= max(6, min(9, (d - b) * .4), inset)
                if not vertical and name_edge_bands is not None and side in name_edge_bands:
                    offset = a-edge if side == 'left' else edge-c
                    near_edge = near_edge or abs(offset-name_edge_bands[side]) <= 2
                if (inside and near_edge and LABEL.fullmatch(token) and
                        (re.search(r"[A-Za-z]", token) or numeric_names and token.isdigit())):
                    labels.append((cy, token, max(3, min(8, (d - b) * .4)), text_index))
                outside = edge - 60 <= cx <= edge + 2 if side == "left" else edge - 2 <= cx <= edge + 60
                complete = True
                if require_complete_numbers:
                    from .ocr_viewports import complete_number
                    complete = complete_number(texts[text_index])
                if outside and NUMBER.fullmatch(token) and complete:
                    numbers.append((d, token, max(4, min(8, (d - b) * .5)), text_index))
            for x, y in leads:
                label_choices = [(abs(y - axis), (index, value, abs(y - axis)))
                                 for axis, value, tolerance, index in labels if abs(y - axis) <= tolerance]
                number_choices = [(abs(y - baseline), (index, value, abs(y - baseline)))
                                  for baseline, value, tolerance, index in numbers if abs(y - baseline) <= tolerance]
                label = _pick_unique(label_choices)
                number = _pick_unique(number_choices)
                if trace is not None:
                    slot_trace.append(dict(point=[y, x] if vertical else [x, y],
                        side=(("top" if side == "left" else "bottom") if vertical else side),
                        name_options=[dict(text_index=p[1][0], text=p[1][1], cost=p[0]) for p in label_choices],
                        number_options=[dict(text_index=p[1][0], text=p[1][1], cost=p[0]) for p in number_choices],
                        selected_name_source=label[0] if label else None,
                        selected_number_source=number[0] if number else None))
                if label is not None and number is not None:
                    if label[1].isdigit() and (label[1] != number[1] or label[0] == number[0]):
                        continue
                    candidates.append({"number": number[1], "name": label[1],
                                       "point": [y, x] if vertical else [x, y],
                                       "number_source": number[0], "label_source": label[0],
                                       "side": (("top" if side == "left" else "bottom") if vertical else side),
                                       "cost": number[2] + label[2]})
    by_source = defaultdict(list)
    for pin in candidates:
        by_source[pin["number_source"]].append((pin["cost"], pin))
    selected = [pin for choices in by_source.values() if (pin := _pick_unique(choices)) is not None]
    occurrences = Counter(pin["number"] for pin in selected)
    labels = Counter(pin["label_source"] for pin in selected)
    result = sorted(({k: pin[k] for k in ("number", "name", "point")} for pin in selected
                     if occurrences[pin["number"]] == 1 and labels[pin["label_source"]] == 1),
                    key=lambda pin: (not pin["number"].isdigit(),
                                     int(pin["number"]) if pin["number"].isdigit() else pin["number"]))
    if trace is not None:
        selected_ids = {id(pin) for pin in selected}
        records = []
        for pin in candidates:
            reasons = []
            if id(pin) not in selected_ids:
                reasons.append('ambiguous_number_source_owner')
            else:
                if occurrences[pin['number']] != 1:
                    reasons.append('duplicate_number')
                if labels[pin['label_source']] != 1:
                    reasons.append('duplicate_name_source')
            records.append(dict(copy.deepcopy(pin), accepted=not reasons, rejected_reasons=reasons))
        trace.update(texts=copy.deepcopy(texts), associations=records,
                     slots=slot_trace, body_inset=body_inset, result=copy.deepcopy(result))
    return result


def confirmed_interior_reference(item, red):
    """An internal caption owns a closed body, never its pin identities."""
    from .small_reference_words import confirmed_reference_score
    from .segment import _rectangle_red_coverage
    from .ic_model_review import model_like
    reference=item.get('text_anchor') or {};model=item.get('model_text_anchor') or {}
    evidence=item.get('closed_frame_evidence') or {};box=item['bbox']
    if evidence.get('bbox')!=box or reference.get('text')!=item.get('designator'):return False
    score=confirmed_reference_score(reference)
    if score is None or score<.95 or model.get('text')!=item.get('name'):return False
    if not isinstance(model.get('text'),str) or not model_like(model['text'],set()):return False
    if (type(model.get('score')) not in (int,float) or not math.isfinite(model['score'])
            or not .9<=model['score']<=1 or _rectangle_red_coverage(red,box)<.95):return False
    rb,mb=reference.get('bbox'),model.get('bbox')
    if any(not isinstance(b,(list,tuple)) or len(b)!=4 or any(
            type(v) not in (int,float) or not math.isfinite(v) for v in b)
            or b[2]<=b[0] or b[3]<=b[1] for b in (rb,mb)):return False
    a,b,c,d=box
    if any(not (a<t[0]<t[2]<c and b<t[1]<t[3]<d) for t in (rb,mb)):return False
    rx,ry=(rb[0]+rb[2])/2,(rb[1]+rb[3])/2
    mx,my=(mb[0]+mb[2])/2,(mb[1]+mb[3])/2;h=rb[3]-rb[1]
    if not (a+.25*(c-a)<rx<a+.75*(c-a)
            and abs(mx-rx)<=max(rb[2]-rb[0],h)
            and .5*h<=my-ry<=3*h):return False
    return all(len(_horizontal_leads(red,box,side,require_complete=True))>=2
               for side in ('left','right'))


def pin_box_reference_credible(item, red, dark, allow_lateral=False, allow_geometry_models=False):
    anchor = (item.get('text_anchor') or {}).get('bbox')
    x1, y1, x2, y2 = item['bbox']
    credible = credible_reference_position(item['bbox'], anchor, allow_lateral=allow_lateral)
    if not credible:
        credible = confirmed_interior_reference(item,red)
    if not credible and allow_geometry_models and item.get('anonymous_model_evidence'):
        from .unanchored_boxes import _header_owner
        from .segment import _rectangle_red_coverage
        model = item['anonymous_model_evidence']
        swapped = [y1, x1, y2, x2]
        lead_count = sum(len(_horizontal_leads(mask, bounds, side, require_complete=True))
                         for mask, bounds in ((red, item['bbox']), (red.T, swapped))
                         for side in ('left', 'right'))
        credible = (_rectangle_red_coverage(red, item['bbox']) >= .95 and lead_count >= 3
                    and _header_owner({'bbox': model['text_bbox']}, item['bbox']))
    if credible and anchor is not None:
        a, b, c, d = anchor
        left, right = max(0, int(np.floor(a))), min(red.shape[1], int(np.ceil(c)))
        top, bottom = max(0, int(np.floor(b))), min(red.shape[0], int(np.ceil(d)))
        foreground = dark[top:bottom, left:right].sum()
        if foreground > 5 and red[top:bottom, left:right].sum() > .5 * foreground:
            credible = False
    return credible


def recover_visible_ic_pins(detections, rgb, read_labels, max_boxes=8, review_labels=None,
                            allow_lateral_references=False, review_numbers=None,
                            recover_isolated_numbers=False, allow_geometry_models=False,
                            measured_name_insets=False, measured_pin_crop=False,
                            review_expanded_labels=None, read_owned_words=None,
                            context_number_review=False, identity_consensus=False, repeated_name_bands=False,
                            review_library_candidates=False, review_candidate_labels=None,
                            crop_boundary_guard=False, complete_box_inventory=False, inventory_limit=32,
                            measured_word_rows=False):
    """Fill empty groups; optionally review explicitly library-origin candidates."""
    if type(measured_word_rows) is not bool:
        raise ValueError('Measured word rows require boolean opt-in')
    if not isinstance(allow_lateral_references, bool):
        raise ValueError('Lateral reference mode must be boolean')
    if not isinstance(context_number_review, bool):
        raise ValueError('Context number review must be boolean')
    if not isinstance(identity_consensus, bool):
        raise ValueError('Identity consensus must be boolean')
    if not isinstance(repeated_name_bands, bool):
        raise ValueError('Repeated name bands must be boolean')
    if not isinstance(review_library_candidates, bool):
        raise ValueError('Library candidate review must be boolean')
    if not isinstance(crop_boundary_guard, bool):
        raise ValueError('Crop boundary guard must be boolean')
    if not isinstance(complete_box_inventory, bool):
        raise ValueError('Complete box inventory must be boolean')
    if not isinstance(inventory_limit, int) or isinstance(inventory_limit, bool) or not 1 <= inventory_limit <= 32:
        raise ValueError('Box inventory limit must be an integer from 1 to 32')
    report = {"boxes_examined": 0, "pins_added": 0, "warnings": [],
              "consensus_boxes": 0, "consensus_pins_added": 0}
    red = _red_mask(rgb)
    if int(red.sum()) < 100:
        if complete_box_inventory:
            report['work_inventory'] = dict(colour_supported=False, selected_indices=[],
                rows=[dict(index=i, reference=d.get('designator'), execution='not_scheduled',
                           reason='no_colour_evidence') for i, d in enumerate(detections) if d.get('type') == 'box'])
        return report
    pixels = np.asarray(rgb).astype(np.int16)
    dark = pixels.max(axis=2) < 190
    # KiCad's teal label overbars use ~{NAME}; a red symbol outline is not a name overbar.
    label_ink = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 2] > pixels[:, :, 0] + 25) & dark
    selected, task_rows = None, {}
    if complete_box_inventory:
        from .pin_work_inventory import plan_pin_work
        inventory = plan_pin_work(detections, red, dark, allow_lateral_references,
            allow_geometry_models, review_library_candidates, inventory_limit, max_boxes)
        report['work_inventory'] = inventory
        report['warnings'].extend(inventory['warnings'])
        selected = set(inventory['selected_indices'])
        task_rows = {row['index']: row for row in inventory['rows']}
        max_boxes = len(selected)
    for index, item in enumerate(detections):
        if selected is not None and index not in selected:
            continue
        reviewing_existing = bool(review_library_candidates and item.get('pins') and
            item.get('pin_candidate_origin') == 'library_edge_candidates')
        if item.get("type") != "box" or item.get("pins") and not reviewing_existing:
            continue
        if report["boxes_examined"] >= max_boxes:
            break
        x1, y1, x2, y2 = item["bbox"]
        credible = pin_box_reference_credible(item, red, dark, allow_lateral_references, allow_geometry_models)
        if not credible:
            report["warnings"].append({"type": "ic_untrusted_reference_anchor",
                                       "designator": item.get("designator")})
            continue
        report["boxes_examined"] += 1
        if index in task_rows:
            task_rows[index]['execution'] = 'started'
        try:
            texts = read_labels(rgb, item["bbox"])
        except Exception as exc:
            if index in task_rows:
                task_rows[index]['execution'] = 'ocr_failed'
            report["warnings"].append({"type": "ic_local_ocr_failed", "designator": item.get("designator"),
                                       "error_type": type(exc).__name__})
            continue
        if index in task_rows:
            task_rows[index]['execution'] = 'ocr_read'
        def pair(observations):
            bands = None
            if repeated_name_bands:
                from .pin_name_bands import horizontal_name_bands
                bands = horizontal_name_bands(item, observations, red)
                report.setdefault('name_band_reviews', []).append(
                    dict(component=item.get('designator'), bands=bands))
            candidate = explicit_numbered_pins(item, observations, red, label_ink=label_ink,
                measured_name_insets=measured_name_insets, name_edge_bands=bands,
                require_complete_numbers=crop_boundary_guard)
            if crop_boundary_guard:
                from .ocr_viewports import retain_baseline
                baseline = explicit_numbered_pins(item, observations, red, label_ink=label_ink,
                    measured_name_insets=measured_name_insets)
                return retain_baseline(baseline, candidate)
            return candidate
        pins = pair(texts)
        if reviewing_existing:
            try:
                if not callable(review_candidate_labels):
                    raise ValueError('Library review requires gray label reader')
                from .library_pin_review import review_library_group
                second = pair(review_candidate_labels(rgb, texts))
                reviewed, library_report = review_library_group(item, pins, second, preserve_supported=True)
                report.setdefault('library_candidate_reviews', []).append(
                    dict(component=item.get('designator'), **library_report))
                if library_report['accepted']:
                    report['pins_added'] += len(reviewed)-len(item['pins'])
                    item['pins'] = reviewed
                    item['pin_candidate_origin'] = 'image_reviewed_library_group'
            except Exception as exc:
                report['warnings'].append(dict(type='library_candidate_review_failed',
                    designator=item.get('designator'), error_type=type(exc).__name__))
            if index in task_rows:
                task_rows[index]['execution'] = 'finished'
            continue
        number_views = {'primary': pins}
        if (callable(review_labels) and len(pins) >= 8 and
                max(x2 - x1, y2 - y1) + 64 > 800 and report["consensus_boxes"] < 2):
            report["consensus_boxes"] += 1
            try:
                from .ic_ocr_review import supplement
                views = review_labels(rgb, item["bbox"])
                first = pair(views['first'])
                second = pair(views['second'])
                number_views.update(tiled_first=first, tiled_second=second)
                combined = supplement(pins, first, second)
                report["consensus_pins_added"] += len(combined) - len(pins)
                pins = combined
                if identity_consensus:
                    from .pin_identity_consensus import review_identity
                    pins, identity_report = review_identity(pins, first, second)
                    report.setdefault('identity_reviews', []).append(
                        dict(component=item.get('designator'), **identity_report))
            except Exception as exc:
                report["warnings"].append({"type": "ic_consensus_review_failed",
                                           "designator": item.get("designator"),
                                           "error_type": type(exc).__name__})
        if pins or recover_isolated_numbers:
            if callable(review_numbers):
                from .isolated_pin_numbers import review_pin_numbers
                try:
                    pins, number_report = review_pin_numbers(item, pins, rgb, review_numbers,
                        supporting_views=number_views if context_number_review else None)
                    report.setdefault('isolated_number_reviews', []).append(
                        dict(component=item.get('designator'), **number_report))
                    report['warnings'].extend(dict(type='ic_number_context_veto',
                        designator=item.get('designator'), **veto)
                        for veto in number_report.get('context_vetoes', []))
                except Exception as exc:
                    report['warnings'].append(dict(type='ic_isolated_number_review_failed',
                        designator=item.get('designator'), error_type=type(exc).__name__))
            if recover_isolated_numbers and callable(review_numbers):
                from .isolated_pin_numbers import recover_isolated_numbered_pins
                try:
                    name_texts = review_labels(rgb, item['bbox'])['first'] if callable(review_labels) else texts
                    pins, recovery_report = recover_isolated_numbered_pins(
                        item, pins, name_texts, rgb, review_numbers)
                    report.setdefault('isolated_number_recovery', []).append(
                        dict(component=item.get('designator'), **recovery_report))
                except Exception as exc:
                    report['warnings'].append(dict(type='ic_isolated_number_recovery_failed',
                        designator=item.get('designator'), error_type=type(exc).__name__))
        if callable(read_owned_words):
            try:
                from .lead_owned_words import recover_lead_owned_words
                pins, local_report = recover_lead_owned_words(item, rgb, pins, read_owned_words,
                    **({'measured_rows':True} if measured_word_rows else {}))
                report.setdefault('lead_owned_words', []).append(
                    dict(component=item.get('designator'), **local_report))
            except Exception as exc:
                report['warnings'].append(dict(type='ic_lead_owned_words_failed',
                    designator=item.get('designator'), error_type=type(exc).__name__))
        if measured_pin_crop:
            padding = measured_pin_crop_padding(red, item['bbox'])
            crop_report = dict(component=item.get('designator'), padding=padding, added=0)
            report.setdefault('measured_pin_crops', []).append(crop_report)
            # Expanded crops change OCR scale and context; they cannot replace primary pins.
            expanded_reader = review_expanded_labels if callable(review_expanded_labels) else review_labels
            if padding > 32 and callable(expanded_reader):
                try:
                    from .ic_ocr_review import supplement
                    views = expanded_reader(rgb, item['bbox'], padding=padding)
                    first = pair(views['first'])
                    second = pair(views['second'])
                    combined = supplement(pins, first, second)
                    crop_report['added'] = len(combined)-len(pins)
                    pins = combined
                except Exception as exc:
                    report['warnings'].append(dict(type='ic_expanded_crop_review_failed',
                        designator=item.get('designator'), error_type=type(exc).__name__))
        if pins or recover_isolated_numbers:
            item["pins"] = pins
            report["pins_added"] += len(pins)
        if index in task_rows:
            task_rows[index]['execution'] = 'finished'
    if complete_box_inventory:
        from .pin_work_inventory import bank_coverage
        report['work_inventory']['after'] = [dict(index=i, reference=item.get('designator'),
            pins=len(item.get('pins', [])), banks=bank_coverage(item, red))
            for i, item in enumerate(detections) if item.get('type') == 'box']
    return report
