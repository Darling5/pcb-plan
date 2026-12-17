"""Keep unowned rectangular symbol evidence without inferring identity or type."""
from .power import _red_mask
from .segment import find_rectangles, split_wires, _iou, _rectangle_red_coverage
from .visible_ic_pins import _horizontal_leads
from .visible_ic_pins import NUMBER
from .ic_model_review import model_like
import math
import copy
import cv2
import numpy as np


def discover_unanchored_boxes(rgb, detections, *, min_side=40, observed_dark_ink=False):
    """Return proposals only; never emit components, pins, or source references.

    The experimental mixed-ink mode also observes dark strokes, including dark
    chromatic pixels where a black lead overlaps a red frame. It does not assign
    a wire role to those pixels, close gaps, or authorize component recovery.
    Existing callers retain their red-only evidence and report format.
    """
    if type(observed_dark_ink) is not bool:
        raise ValueError('observed_dark_ink must be boolean')
    red = _red_mask(rgb)
    if observed_dark_ink:
        red = red | (np.asarray(rgb).max(axis=2) < 100)
    coverage_key = 'observed_edge_coverage' if observed_dark_ink else 'red_edge_coverage'
    rectangles = find_rectangles(split_wires(red.astype('uint8'), min_side, 8)['segments'],
                                 min_side, deduplicate=False)
    proposals, rejected = [], []
    for box in rectangles:
        if _rectangle_red_coverage(red, box) < .95:
            continue
        owners = [item.get('designator') for item in detections if _iou(box, item['bbox']) > .2]
        if owners:
            rejected.append(dict(bbox=list(box), reason='existing_component', owners=owners))
            continue
        swapped = [box[1], box[0], box[3], box[2]]
        leads = {side: [list(p) for p in _horizontal_leads(red, box, side, require_complete=True)]
                 for side in ('left', 'right')}
        for side, direction in (('left', 'top'), ('right', 'bottom')):
            leads[direction] = [[y, x] for x, y in
                                _horizontal_leads(red.T, swapped, side, require_complete=True)]
        if sum(map(len, leads.values())) < 3:
            continue
        if any(_iou(box, old['bbox']) > .5 for old in proposals):
            continue
        proposal = dict(bbox=list(box), complete_leads=leads, identity=None, type=None,
                        classification_required=True)
        proposal[coverage_key] = _rectangle_red_coverage(red, box)
        if observed_dark_ink:
            proposal['observed_ink_mode'] = 'red_or_dark'
        proposals.append(proposal)
    return dict(proposals=proposals, rejected=rejected)


def _header_owner(text, box):
    a, b, c, d = text['bbox']
    x1, y1, x2, y2 = box
    if not x1 <= (a+c)/2 <= x2 or c-a < 1.5*(d-b) or d <= b:
        return False
    gap = y1-d if d <= y1 else b-y2 if b >= y2 else -1
    return 0 <= gap <= min(96, max(32, 4*(d-b)))


def agreed_header_model(proposal, views, candidates, known=()):
    """Require one uniquely owned exterior model in each view; never use pin text."""
    if len(views) != 2:
        return None
    readings = []
    known = {s.upper() for s in known}
    for view in views:
        eligible = []
        for text in view:
            token = str(text.get('text', '')).strip()
            if text.get('score', 0) < .9 or not model_like(token, known):
                continue
            owners = [p for p in candidates if _header_owner(text, p['bbox'])]
            if len(owners) == 1 and owners[0] is proposal:
                eligible.append(text)
        if len(eligible) != 1:
            return None
        readings.append(eligible[0])
    first, second = readings
    centre = lambda b: [(b[0]+b[2])/2, (b[1]+b[3])/2]
    if (first['text'].strip() != second['text'].strip() or
            math.dist(centre(first['bbox']), centre(second['bbox'])) > 3):
        return None
    return dict(model=first['text'].strip(), text_bbox=list(first['bbox']),
                confidence=min(first['score'], second['score']),
                evidence='two_view_exterior_model', hidden_reference_inferred=False)


def uncertain_header_model(proposal, views, candidates):
    """Keep geometric role evidence without selecting a disputed model word."""
    if len(views) != 2:
        return None
    readings = []
    for view in views:
        eligible = []
        for text in view:
            owners = [p for p in candidates if _header_owner(text, p['bbox'])]
            if (text.get('score', 0) >= .9 and model_like(str(text.get('text', '')).strip(), set())
                    and len(owners) == 1 and owners[0] is proposal):
                eligible.append(text)
        if len(eligible) != 1:
            return None
        readings.append(eligible[0])
    tokens = {r['text'].strip() for r in readings}
    centre = lambda b: [(b[0]+b[2])/2, (b[1]+b[3])/2]
    if len(tokens) != 2 or math.dist(centre(readings[0]['bbox']), centre(readings[1]['bbox'])) > 3:
        return None
    return dict(model=None, text_bbox=list(readings[0]['bbox']),
                candidate_models=sorted(tokens), confidence=min(r['score'] for r in readings),
                evidence='unresolved_two_view_exterior_model', model_verified=False,
                hidden_reference_inferred=False)


def probe_header_disagreement(proposal, views, candidates, rgb, recognize):
    """Diagnostic proposal only: transformed views can repeat the same wrong word."""
    uncertain = uncertain_header_model(proposal, views, candidates)
    if uncertain is None:
        return None
    readings = [next(t for t in view if t.get('text', '').strip() in uncertain['candidate_models']
                     and _header_owner(t, proposal['bbox'])) for view in views]
    tokens = set(uncertain['candidate_models'])
    a = max(0, math.floor(min(t['bbox'][0] for t in readings))-2)
    b = max(0, math.floor(min(t['bbox'][1] for t in readings))-2)
    c = min(rgb.shape[1], math.ceil(max(t['bbox'][2] for t in readings))+2)
    d = min(rgb.shape[0], math.ceil(max(t['bbox'][3] for t in readings))+2)
    patch = rgb[b:d, a:c]
    if not patch.size:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    binary = cv2.copyMakeBorder(binary, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    jobs = [cv2.cvtColor(cv2.resize(binary, None, fx=3, fy=3, interpolation=mode), cv2.COLOR_GRAY2RGB)
            for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST)]
    words = recognize(jobs)
    if len(words) != 2:
        raise ValueError('Header recognition length mismatch')
    token = str(words[0].get('text', '')).strip()
    if (token not in tokens or token != str(words[1].get('text', '')).strip()
            or min(w.get('score', 0) for w in words) < .95):
        return None
    original = next(r for r in readings if r['text'].strip() == token)
    return dict(model=token, text_bbox=list(original['bbox']),
                confidence=min(w['score'] for w in words),
                evidence='unverified_isolated_view_proposal', verification_required=True,
                hidden_reference_inferred=False)


def recover_modelled_boxes(detections, rgb, read_labels, *, max_proposals=8):
    result = copy.deepcopy(detections)
    report = discover_unanchored_boxes(rgb, detections)
    report.update(added=[], updated=[], warnings=[], model_decisions=[])
    proposals = report['proposals']
    suspects = [i for i, d in enumerate(detections) if d['type'] == 'box' and
                (d.get('name') is None or NUMBER.fullmatch(str(d.get('name', ''))))]
    targets = proposals+[dict(bbox=list(detections[i]['bbox']), existing_index=i) for i in suspects]
    owners = targets+[dict(bbox=d['bbox']) for i, d in enumerate(detections) if i not in suspects]
    used = {d.get('designator') for d in detections}
    for proposal in targets[:max_proposals]:
        a, b, c, d = proposal['bbox']
        views = []
        try:
            for reach in (96, 64):
                texts = []
                for bounds in ([max(0, a-16), max(0, b-reach), min(rgb.shape[1], c+16), b],
                               [max(0, a-16), d, min(rgb.shape[1], c+16), min(rgb.shape[0], d+reach)]):
                    if bounds[3] > bounds[1]:
                        texts.extend(read_labels(rgb, bounds, padding=0))
                views.append(texts)
            model = agreed_header_model(proposal, views, owners)
            if model is None and 'existing_index' not in proposal:
                model = uncertain_header_model(proposal, views, owners)
            report['model_decisions'].append(dict(bbox=list(proposal['bbox']), accepted=model,
                views=[[dict(text=t.get('text'), score=t.get('score'), bbox=t['bbox'],
                             model_like=model_like(str(t.get('text', '')).strip(), set()),
                             owner_boxes=[p['bbox'] for p in owners if _header_owner(t, p['bbox'])])
                        for t in view[:256]] for view in views]))
        except Exception as exc:
            report['warnings'].append(dict(type='unanchored_model_ocr_failed', error_type=type(exc).__name__))
            continue
        if model is None:
            continue
        if 'existing_index' in proposal:
            item = result[proposal['existing_index']]
            if item.get('name') != model['model']:
                report['updated'].append(dict(component=item['designator'], before=item.get('name'),
                                              after=model['model'], evidence=model))
                item['name'] = model['model']
            continue
        serial = 1
        while f'UNRESOLVED_BOX_{serial:04d}' in used:
            serial += 1
        cid = f'UNRESOLVED_BOX_{serial:04d}'
        used.add(cid)
        result.append(dict(designator=cid, type='box', bbox=list(proposal['bbox']),
                           centre=[(a+c)/2, (b+d)/2], orientation='box', pins=[],
                           name=model['model'], value=None, score=model['confidence'],
                           anonymous_model_evidence=model))
        report['added'].append(dict(component=cid, bbox=list(proposal['bbox']), model=model))
    return result, report
