"""Model-word evidence owned by a measured body, independent of pin inference."""
from collections import defaultdict
import copy
import math

import cv2
import numpy as np

from .ic_model_review import anchor_side, centre, model_like, near_anchor
from .power import _red_mask, classify_power_label
from .segment import _rectangle_red_coverage
from .visible_ic_pins import NUMBER


def measured_reference_owned(item, bodies):
    """Keep literal reference proof only when one measured frame owns it."""
    anchor=item.get('text_anchor') or {};proof=anchor.get('measured_reference_confirmation') or {}
    literal=item.get('designator');bounds=anchor.get('bbox');glyph=proof.get('bbox')
    def strong(row):
        score=row.get('score')
        return (type(score) in (float,int) and math.isfinite(score) and .9<=score<=1
                and row.get('text')==literal)
    readings=proof.get('readings',[])
    if (not literal or not strong(anchor) or proof.get('text')!=literal
            or proof.get('reference_orientation',0)!=0 or len(readings)!=2
            or not all(strong(r) for r in readings) or not bounds or not glyph):return False
    if len(bounds)!=4 or len(glyph)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in bounds+glyph):return False
    a,b,c,d=bounds;ga,gb,gc,gd=glyph
    if not a<=ga<gc<=c or not b<=gb<gd<=d or math.dist(centre(bounds),centre(glyph))>3:return False
    font=d-b;x=(a+c)/2
    if font<=0:return False
    owners=[]
    for body in bodies:
        x1,y1,x2,y2=body['bbox']
        if x1<x<x2 and (0<=y1-d<=4*font or 0<=b-y2<=4*font):owners.append(body)
    return len(owners)==1 and owners[0] is item



def observed_reference_word(text, items):
    """Reference roles belong to observed glyph locations, not page-wide tokens."""
    token = str(text.get('text', '')).strip().upper()
    bounds = text.get('bbox')
    def valid(value):
        return (isinstance(value, (list, tuple)) and len(value) == 4
                and all(type(v) in (int, float) and math.isfinite(v) for v in value)
                and value[0] < value[2] and value[1] < value[3])
    if not valid(bounds):
        return False
    for item in items:
        if token != str(item.get('designator') or '').upper():
            continue
        anchor = item.get('text_anchor') or {}
        other = anchor.get('bbox')
        if str(anchor.get('text', '')).strip().upper() != token or not valid(other):
            continue
        if (max(bounds[0], other[0]) < min(bounds[2], other[2])
                and max(bounds[1], other[1]) < min(bounds[3], other[3])):
            return True
    return False


def model_word_role(text, item, bodies):
    a, b, c, d = map(float, text['bbox'])
    x1, y1, x2, y2 = item['bbox']
    width, height = x2-x1, y2-y1
    if (x1+width/4 < a < c < x2-width/4 and
            y1+height/4 < b < d < y2-height/4):
        return 'interior_title'
    trusted = item.get('reference_evidence') in {
        'local_body_reference_ownership', 'local_body_two_view'} or (
        classify_power_label(str(item.get('name') or '')) is None and
        measured_reference_owned(item, bodies))
    inside_any = any(p['bbox'][0] <= centre(text['bbox'])[0] <= p['bbox'][2] and
                     p['bbox'][1] <= centre(text['bbox'])[1] <= p['bbox'][3] for p in bodies)
    if trusted and not inside_any and near_anchor(text, item):
        return 'verified_reference_exterior'
    return None


def opposite_face_role(text, item, bodies, known, *, confirm_existing=False):
    """A literal model across the body from its observed reference label."""
    anchor=item.get('text_anchor') or {}
    score=anchor.get('score')
    if (anchor.get('text','').strip()!=item.get('designator') or
            type(score) not in (int,float) or not math.isfinite(score) or not .9<=score<=1):
        return None
    side=anchor_side(item)
    if side is None:return None
    current=str(item.get('name') or '')
    pin_names={str(p.get('name','')).upper() for p in item.get('pins',[])}
    # A valid existing model or intentional displayed supply value is not
    # replaced merely because another model-shaped word occurs nearby.
    if classify_power_label(current) is not None:return None
    if model_like(current,known) and current.upper() not in pin_names:
        if not confirm_existing or str(text.get('text','')).strip().upper()!=current.upper():
            return None
    a,b,c,d=text['bbox'];x,y=centre(text['bbox'])
    x1,y1,x2,y2=item['bbox'];ab=anchor['bbox'];font=ab[3]-ab[1]
    if font<=0 or not .35*font<=d-b<=2*font or c-a<1.5*(d-b):return None
    if any(p['bbox'][0]<=x<=p['bbox'][2] and p['bbox'][1]<=y<=p['bbox'][3] for p in bodies):return None
    gap=(y-y2) if side=='above' else (y1-y)
    if not 0<gap<=4*font:return None
    aligned=(abs(a-x1)<=max(ab[2]-ab[0],2*font) or abs(x-(x1+x2)/2)<=font)
    if not aligned or min(c,x2)<=max(a,x1):return None
    return 'opposite_reference_face'


def opposite_model_views(rgb,red,item,bounds):
    """Check complete exterior glyphs while retaining the raw frame in OCR.

    Some drawings print the model directly against the frame. Cropping at the
    frame cuts the letters, so only exclude proven frame ink from the boundary
    completeness check, never from the recognition images.
    """
    from .single_terminal_frames import measured_frame_border_region
    frame=measured_frame_border_region(red,[round(v) for v in item['bbox']])
    if frame is None:return None
    left,top,right,bottom=bounds
    if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:return None
    patch=rgb[top:bottom,left:right]
    pixels=patch.astype(np.int16)
    ink=pixels.max(axis=2)<225
    proof=ink.copy();a,b,c,d=map(round,item['bbox'])
    for horizontal,face,start,end,extent in (
            (False,a,b+2,d-1,rgb.shape[1]),(False,c,b+2,d-1,rgb.shape[1]),
            (True,b,a+2,c-1,rgb.shape[0]),(True,d,a+2,c-1,rgb.shape[0])):
        for cross in range(max(0,face-12),min(extent,face+13)):
            sample=red[cross,start:end] if horizontal else red[start:end,cross]
            if not sample.size or sample.mean()<.85:continue
            if horizontal and top<=cross<bottom:
                x1=max(left,frame[0]);x2=min(right,frame[2])
                if x1<x2:proof[cross-top,x1-left:x2-left]&=~red[cross,x1:x2]
            elif not horizontal and left<=cross<right:
                y1=max(top,frame[1]);y2=min(bottom,frame[3])
                if y1<y2:proof[y1-top:y2-top,cross-left]&=~red[y1:y2,cross]
    yy,xx=np.nonzero(proof)
    if (len(xx)<3 or yy.max()-yy.min()<4 or proof[0].any() or proof[-1].any()
            or proof[:,0].any() or proof[:,-1].any()):return None
    raw=cv2.copyMakeBorder(patch,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
    return dict(views=[cv2.resize(raw,None,fx=3,fy=3,interpolation=method)
                      for method in (cv2.INTER_CUBIC,cv2.INTER_NEAREST)],
                glyph_bounds=[left+int(xx.min()),top+int(yy.min()),
                              left+int(xx.max())+1,top+int(yy.max())+1])


def recover_model_words(items, rgb, texts, recognize, known=(), max_words=32,
                        *, opposite_faces=False, confirm_existing=False):
    if type(opposite_faces) is not bool or type(confirm_existing) is not bool:
        raise ValueError('Opposite model faces require boolean opt-in')
    result = copy.deepcopy(items)
    report = dict(accepted=[], rejected=[], warnings=[], candidate_words=0, views=0)
    if not callable(recognize):
        report['warnings'].append(dict(type='owned_model_word_reader_unavailable'))
        return result, report
    if not isinstance(max_words, int) or isinstance(max_words, bool) or max_words < 1:
        raise ValueError('Model word budget must be positive integer')
    known = {str(word).upper() for word in known}
    red = _red_mask(rgb)
    bodies = [item for item in result if item.get('type') == 'box' and
              _rectangle_red_coverage(red, item['bbox']) >= .95]
    grouped = defaultdict(list)
    for text in texts:
        token = str(text.get('text', '')).strip()
        if observed_reference_word(text, result):
            continue
        score = text.get('score')
        if (not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)
                or not .9 <= score <= 1 or (NUMBER.fullmatch(token) and token.upper() not in known) or
                classify_power_label(token) is not None or not model_like(token, known)):
            continue
        owners = [(item, model_word_role(text, item, bodies) or
                   (opposite_face_role(text,item,bodies,known,confirm_existing=confirm_existing)
                    if opposite_faces else None))
                  for item in bodies]
        owners = [(item, role) for item, role in owners if role is not None
                  and token.upper() != str(item.get('designator') or '').upper()]
        if len(owners) != 1:
            continue
        item, role = owners[0]
        if any(str(pin.get('name', '')).upper() == token.upper() for pin in item.get('pins', [])):
            continue
        index = next(i for i, candidate in enumerate(result) if candidate is item)
        grouped[index].append(dict(token=token, bbox=list(map(float, text['bbox'])), role=role))
    plans = []
    for index, rows in grouped.items():
        primary=[row for row in rows if row['role']!='opposite_reference_face']
        if primary:
            deferred=[row for row in rows if row['role']=='opposite_reference_face']
            if deferred:report.setdefault('deferred_opposite_faces',[]).append(dict(reference=result[index].get('designator'),words=deferred,reason='direct_owned_model_candidate_present'))
            rows=primary
        words = {row['token'].upper() for row in rows}
        item = result[index]
        if len(words) != 1:
            report['rejected'].append(dict(reference=item.get('designator'), reason='conflicting_model_words'))
            continue
        if str(item.get('name') or '').upper() in words and not confirm_existing:
            continue
        for row in rows:
            plans.append((index, row))
    report['candidate_words'] = len(plans)
    if len(plans) > max_words:
        report['warnings'].append(dict(type='owned_model_word_budget_exceeded'))
        return result, report
    jobs, active = [], []
    for index, row in plans:
        a, b, c, d = row['bbox']
        padding = max(2, math.ceil((d-b)/8))
        left, top = max(0, math.floor(a)-padding), max(0, math.floor(b)-padding)
        right, bottom = min(rgb.shape[1], math.ceil(c)+padding), min(rgb.shape[0], math.ceil(d)+padding)
        if not (left < a < c < right and top < b < d < bottom):
            report['rejected'].append(dict(reference=result[index].get('designator'), reason='clipped_model_word'))
            continue
        patch = cv2.copyMakeBorder(rgb[top:bottom, left:right], 2, 2, 2, 2,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))
        if row['role']=='opposite_reference_face':
            item=result[index]
            observed=opposite_model_views(rgb,red,item,[left,top,right,bottom])
            if observed is None:
                report['rejected'].append(dict(reference=item.get('designator'),reason='clipped_opposite_model_word'))
                continue
            jobs.extend(observed['views'])
            row=dict(row,glyph_bounds=observed['glyph_bounds'])
            active.append((index,row))
            continue
        for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
        active.append((index, row))
    try:
        readings = recognize(jobs) if jobs else []
        if len(readings) != len(jobs):
            raise ValueError('Model word result count mismatch')
        report['views'] = len(jobs)
        votes = defaultdict(list)
        for position, (index, row) in enumerate(active):
            pair = readings[2*position:2*position+2]
            confirmed = all(isinstance(r.get('score'), (int, float)) and not isinstance(r['score'], bool)
                and math.isfinite(r['score']) and .9 <= r['score'] <= 1
                and str(r.get('text', '')).strip().upper() == row['token'].upper() for r in pair)
            votes[index].append((row, pair, confirmed))
        for index, rows in votes.items():
            if not all(confirmed for _, _, confirmed in rows):
                report['rejected'].append(dict(reference=result[index].get('designator'), reason='model_word_disagreement'))
                continue
            item = result[index]
            name = rows[0][0]['token']
            proof=dict(reference=item.get('designator'),before=item.get('name'),after=name,
                       evidence=[dict(**row,readings=pair) for row,pair,_ in rows])
            if confirm_existing:report.setdefault('confirmed_models',[]).append(copy.deepcopy(proof))
            if item.get('name')!=name:report['accepted'].append(proof)
            item['name'] = name
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as error:
        report['accepted'] = []
        report.pop('confirmed_models',None)
        report['warnings'].append(dict(type='owned_model_word_failed', error_type=type(error).__name__))
        return copy.deepcopy(items), report
    return result, report
