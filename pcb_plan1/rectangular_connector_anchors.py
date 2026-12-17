"""Recover exterior connector identities from unowned frames and visible leads.

Only reads pixels; two OCR views must agree on reference and printed model.
Numbered pins remain the responsibility of the existing visible-pin recovery.
"""
import copy
import math
import re
import numpy as np

import cv2

from .unanchored_boxes import discover_unanchored_boxes


REFERENCE = re.compile(r'(?:J|CN|P)[0-9]+[A-Z]?')
MODEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/+\-]{3,63}')
DESCRIPTIVE_MODEL = re.compile(r'(?:[A-Za-z]{1,24}[-_/]){1,3}[A-Za-z]{1,24}')


def _reference_confirmed(reference,reads,measured):
    def valid(row,threshold):
        return (isinstance(row,dict) and isinstance(row.get('text'),str)
                and row['text'].strip()==reference['text'] and type(row.get('score')) in (int,float)
                and math.isfinite(row['score']) and threshold<=row['score']<=1)
    if len(reads)!=2:return False
    if not measured:return all(valid(r,.99) for r in reads)
    # Two high-confidence observations remain mandatory. The source detector
    # and tight raw crops are separate observations; both isolated views must
    # agree as well. A strong but contrary reading can never vote this through.
    return (all(valid(r,.98) for r in reads) and valid(reference,.99)
            and sum(valid(r,.99) for r in [reference]+reads)>=2)


def slender_banks(proposals):
    """Single-bank, regularly pitched frames; narrow alone is not evidence."""
    selected=[]
    for p in proposals:
        a,b,c,d=p['bbox'];leads=p['complete_leads']
        if not 8<=c-a or d-b<4*(c-a):continue
        banks=[side for side in ('left','right') if len(leads[side])>=4]
        if len(banks)!=1:continue
        side=banks[0]
        if any(leads[s] for s in leads if s!=side):continue
        ys=sorted(q[1] for q in leads[side]);gaps=np.diff(ys);pitch=float(np.median(gaps))
        if pitch<8 or np.mean((gaps>=.75*pitch)&(gaps<=1.25*pitch))<.8:continue
        selected.append(dict(p,connector_bank=side,observed_pitch=pitch))
    return selected


def _use_visible_contact_labels(rgb, proposal, pins):
    """Use a confirmed exterior numeral when the frame row contains only its lead."""
    left, top, right, bottom = proposal['bbox']
    if right - left < 14:
        return []
    x1, x2 = round(left) + 4, round(right) - 3
    pitch = proposal['observed_pitch']
    half, lead_band = int(pitch / 3), max(2, round(pitch / 6))
    if half <= lead_band:
        return []
    assigned = []
    for pin in pins:
        number = pin['number']
        if pin['name'] or re.fullmatch(r'[0-9]{1,4}', number) is None:
            continue
        y = round(pin['point'][1])
        if not (top < y - half and y + half < bottom):
            continue
        above = rgb[y-half:y-lead_band, x1:x2]
        below = rgb[y+lead_band+1:y+half+1, x1:x2]
        if not (above.size and below.size):
            continue
        background = above[0, 0]
        if not (np.all(above == background) and np.all(below == background)):
            continue
        middle = rgb[y-lead_band:y+lead_band+1, x1:x2]
        ink = np.any(middle != background, axis=2)
        if proposal['connector_bank'] == 'right':
            ink = ink[:, ::-1]
        # A lead enters from the wall. A detached stroke can be a label.
        if np.any(ink[:, 1:] & ~ink[:, :-1]):
            continue
        if not np.any(ink):
            continue
        pin['name'] = number
        assigned.append(number)
    return assigned


def recover_connectors(detections, rgb, read_views, *, include_slender=False,read_numbers=None,
                       descriptive_models=False,measured_captions=False):
    if type(include_slender) is not bool:raise ValueError('Slender connector mode must be boolean')
    if type(descriptive_models) is not bool:raise ValueError('Descriptive connector model mode must be boolean')
    if type(measured_captions) is not bool or measured_captions and not include_slender:
        raise ValueError('Measured connector captions require boolean slender mode')
    report = dict(added=[], rejected=[], views=0)
    if not callable(read_views):
        report['unavailable_reader'] = True
        return detections, report
    proposals = discover_unanchored_boxes(rgb, detections, min_side=40)['proposals']
    if include_slender:
        narrow=slender_banks(discover_unanchored_boxes(rgb,detections,min_side=8)['proposals'])
        for p in narrow:
            if not any(all(abs(x-y)<=2 for x,y in zip(p['bbox'],q['bbox'])) for q in proposals):proposals.append(p)
    height, width = rgb.shape[:2]
    proposals = [p for p in proposals if
                 (p['bbox'][2]-p['bbox'][0])*(p['bbox'][3]-p['bbox'][1]) < width*height*.35
                 and sum(map(len,p['complete_leads'].values())) >= 3]
    if len(proposals) > 32:
        report['budget_exceeded'] = True
        return detections, report
    jobs, candidates = [], []
    for p in proposals:
        a,b,c,d = p['bbox']
        if p.get('connector_bank')=='left':
            bounds=[math.ceil(c)+2,max(0,math.floor(b)-8),min(width,math.ceil(c)+192),min(height,math.ceil(d)+8)]
        elif p.get('connector_bank')=='right':
            bounds=[max(0,math.floor(a)-192),max(0,math.floor(b)-8),math.floor(a)-2,min(height,math.ceil(d)+8)]
        else:
            bounds = [max(0,math.floor(a)-16),max(0,math.floor(b)-72),
                      min(width,math.ceil(c)+16),math.floor(b)]
        left,top,right,bottom = bounds
        if bottom-top < 12 or right-left<12:
            continue
        candidates.append(dict(proposal=p,bounds=bounds))
        jobs.extend(cv2.resize(rgb[top:bottom,left:right],None,fx=3,fy=3,interpolation=mode)
                    for mode in (cv2.INTER_CUBIC,cv2.INTER_NEAREST))
        leads = p['complete_leads']
        if (measured_captions and 4 <= len(leads['left']) == len(leads['right']) <= 20
                and not leads['top'] and not leads['bottom']
                and all(abs(first[1] - second[1]) <= 2
                        for first, second in zip(sorted(leads['left'], key=lambda pin: pin[1]),
                                                 sorted(leads['right'], key=lambda pin: pin[1])))):
            lower = [max(0, math.floor(a) - 16), math.ceil(d),
                     min(width, math.ceil(c) + 16), min(height, math.ceil(d) + 72)]
            x1, y1, x2, y2 = lower
            if y2 - y1 >= 12:
                candidates.append(dict(proposal=p, bounds=lower, below=True))
                jobs.extend(cv2.resize(rgb[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=mode)
                            for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST))
    try:
        readings = read_views(jobs) if jobs else []
        if len(readings) != len(jobs):
            raise ValueError('Connector OCR view count mismatch')
        observations = [];contact_candidates=0
        for i,candidate in enumerate(candidates):
            p=candidate['proposal'];left,top,_,_=candidate['bounds'];views=[]
            for view in readings[2*i:2*i+2]:
                refs=[];models=[]
                for t in view:
                    score=t.get('score',0);token=t.get('text','').strip()
                    if type(score) not in (int,float) or not math.isfinite(score) or not .9<=score<=1:
                        continue
                    a,b,c,d=t['bbox'];box=[left+a/3,top+b/3,left+c/3,top+d/3]
                    # The word must lie outside exactly one compatible frame.
                    def owns(q):
                        x1,y1,x2,y2=q['bbox']
                        if candidate.get('below'):
                            return x1 <= (box[0] + box[2]) / 2 <= x2 and -2 <= box[1] - y2 <= 72
                        if q.get('connector_bank')=='left':return y1<(box[1]+box[3])/2<y2 and 0<box[0]-x2 and box[2]-x2<=192
                        if q.get('connector_bank')=='right':return y1<(box[1]+box[3])/2<y2 and 0<x1-box[2] and x1-box[0]<=192
                        return x1<=(box[0]+box[2])/2<=x2 and 0<=y1-box[3]<=72
                    owners=[q for q in proposals if owns(q)]
                    if len(owners)!=1 or owners[0] is not p:
                        continue
                    if REFERENCE.fullmatch(token):refs.append(dict(text=token,bbox=box,score=score))
                    elif (MODEL.fullmatch(token) and (
                          re.search(r'[0-9]',token) and
                          (re.search(r'[A-Za-z\-]',token) or include_slender and re.fullmatch(r'[0-9]{4,24}',token))
                          or descriptive_models and DESCRIPTIVE_MODEL.fullmatch(token))):
                        models.append(dict(text=token,bbox=box,score=score))
                if p.get('connector_bank') and len(refs)==1:
                    ry=(refs[0]['bbox'][1]+refs[0]['bbox'][3])/2
                    models=[m for m in models if abs((m['bbox'][1]+m['bbox'][3])/2-ry)<=max(48,2*p['observed_pitch'])]
                views.append((refs,models))
            # A full-height side strip can confuse the page angle classifier.
            # Confirm a uniquely observed literal with two isolated source views;
            # do not repair or infer the reference text itself.
            reference_tokens={r['text'] for refs,_ in views for r in refs}
            if include_slender and callable(read_numbers) and len(reference_tokens)==1 and any(len(refs)!=1 for refs,_ in views):
                ref=next(r for refs,_ in views for r in refs)
                if measured_captions:
                    from .symbol_caption_ownership import measure_caption_word
                    measured=measure_caption_word(rgb,dict(ref,complete=True))
                    if measured is None:
                        report['rejected'].append(dict(reference=ref['text'],reason='reference_ink_not_isolated'));continue
                    if measured['measured_word_extent']['ink_family'] not in ('teal','achromatic'):
                        report['rejected'].append(dict(reference=ref['text'],reason='reference_ink_role'));continue
                    ref=dict(ref,bbox=measured['bbox'],measured_word_extent=measured['measured_word_extent'])
                x1,y1,x2,y2=ref['bbox'];x1=max(0,math.floor(x1)-2);y1=max(0,math.floor(y1)-2)
                x2=min(width,math.ceil(x2)+2);y2=min(height,math.ceil(y2)+2)
                if x1<x2 and y1<y2:
                    raw=rgb[y1:y2,x1:x2];gray=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
                    mono=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
                    source_views=([(raw,cv2.INTER_CUBIC),(raw,cv2.INTER_NEAREST)] if measured_captions else
                                  [(raw,cv2.INTER_CUBIC),(cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB),cv2.INTER_CUBIC)])
                    jobs2=[cv2.resize(cv2.copyMakeBorder(v,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255)),None,fx=4,fy=4,interpolation=mode)
                           for v,mode in source_views]
                    confirms=read_numbers(jobs2)
                    if _reference_confirmed(ref,confirms,measured_captions):
                        ref=dict(ref,score=min(t['score'] for t in confirms),isolated_reference_readings=confirms)
                        repaired=[]
                        for _,models in views:
                            if p.get('connector_bank'):
                                ry=(ref['bbox'][1]+ref['bbox'][3])/2
                                models=[m for m in models if abs((m['bbox'][1]+m['bbox'][3])/2-ry)<=max(48,2*p['observed_pitch'])]
                            repaired.append(([ref],models))
                        views=repaired
                    else:
                        report['rejected'].append(dict(reference=ref['text'],reason='isolated_reference_disagreement',readings=confirms))
            if not all(len(refs)==len(models)==1 for refs,models in views):
                continue
            if (views[0][0][0]['text']!=views[1][0][0]['text'] or
                    views[0][1][0]['text']!=views[1][1][0]['text']):
                report['rejected'].append(dict(bbox=p['bbox'],reason='view_disagreement'))
                continue
            one,two=views[0][0][0],views[1][0][0]
            center=lambda box:((box[0]+box[2])/2,(box[1]+box[3])/2)
            if math.dist(center(one['bbox']),center(two['bbox']))>3:
                continue
            model_one,model_two=views[0][1][0],views[1][1][0]
            if math.dist(center(model_one['bbox']),center(model_two['bbox']))>3:continue
            if p.get('connector_bank') and abs(center(model_one['bbox'])[1]-center(one['bbox'])[1])>max(48,2*p['observed_pitch']):continue
            pins=[];contact_report=None
            if candidate.get('below'):
                requested = len(p['complete_leads']['left']) + len(p['complete_leads']['right'])
                if not callable(read_numbers) or contact_candidates + requested > 512:
                    continue
                contact_candidates += requested
                from .visible_connector_contacts import read_connector_contacts
                contact_report = {}
                for side in ('left', 'right'):
                    side_pins, contact_report[side] = read_connector_contacts(
                        rgb, dict(p, connector_bank=side), read_numbers)
                    pins.extend(side_pins)
                if len(pins) != requested or len({pin['number'] for pin in pins}) != requested:
                    report['rejected'].append(dict(reference=one['text'], reason='unconfirmed_dual_bank_contacts'))
                    continue
            if p.get('connector_bank') and callable(read_numbers):
                requested=len(p['complete_leads'][p['connector_bank']])
                if contact_candidates+requested>512:
                    report['rejected'].append(dict(reference=one['text'],reason='page_contact_budget'));continue
                contact_candidates+=requested
                from .visible_connector_contacts import read_connector_contacts
                pins,contact_report=read_connector_contacts(rgb,p,read_numbers)
                if len(pins)<4:
                    report['rejected'].append(dict(reference=one['text'],reason='insufficient_observed_contacts',detail=contact_report));continue
                if measured_captions:
                    contact_report['visible_numeric_labels'] = _use_visible_contact_labels(rgb, p, pins)
            observations.append(dict(designator=one['text'],type='box',name=model_one['text'],value=None,
                bbox=list(p['bbox']),centre=list(center(p['bbox'])),orientation='box',score=one['score'],
                pins=pins,text_anchor=one,closed_frame_evidence=dict(bbox=list(p['bbox'])),
                connector_contact_review=contact_report,
                connector_anchor_evidence=('regular_single_bank_two_view_exterior' if p.get('connector_bank')
                                           else 'closed_frame_visible_leads_two_view_header')))
    except (ValueError,TypeError,KeyError,RuntimeError) as error:
        report['error_type']=type(error).__name__
        return detections,report
    report['views']=len(jobs)
    known={d['designator'] for d in detections}
    additions=[]
    for item in observations:
        cid=item['designator']
        if cid in known or sum(d['designator']==cid for d in observations)!=1:
            report['rejected'].append(dict(reference=cid,reason='reference_conflict'))
            continue
        additions.append(item)
    report['added']=[dict(reference=d['designator'],model=d['name'],bbox=d['bbox'],pins=len(d['pins'])) for d in additions]
    return copy.deepcopy(detections)+additions,report
