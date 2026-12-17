"""Commit image-confirmed terminals before wire extraction, with aligned cuts.

Only bounded red leads in a repeated bank are eligible. Neutral connected ink
can extend along a wire, so its observed endpoint is deliberately not committed.
Existing unresolved pins survive; no sequential numbering is generated.
"""
import copy
import hashlib
import math
from collections import Counter
from .frame_caption_detection import detection_proof


def commit_bank_pins(detections,rgb,inventory,review,resolved):
    result=copy.deepcopy(detections)
    report=dict(updated=[],rejected=[],added=0,moved=0,library_coordinates_used=False)
    if review.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():
        raise ValueError('Terminal observations belong to another image')
    refs=Counter(d.get('designator') for d in detections)
    observed={b['component']:b for b in inventory['bodies']}
    proposals=resolved['proposals']
    claims=Counter((p['component'],p['number']) for p in proposals)
    positions=Counter((p['component'],tuple(p['point'])) for p in proposals)
    for target in result:
        cid=target.get('designator');body=observed.get(cid)
        if refs[cid]!=1 or target.get('type')!='box' or body is None:continue
        if body['ink_family']!='red' or list(target['bbox'])!=body['bbox']:continue
        old=target.get('pins',[])
        if len({str(p['number']) for p in old})!=len(old):continue
        before=copy.deepcopy(old);by_number={str(p['number']):p for p in old}
        changed=[]
        for p in proposals:
            if p['component']!=cid or claims[cid,p['number']]!=1 or positions[cid,tuple(p['point'])]!=1:continue
            banks=[b for b in body['banks'] if b['side']==p['side'] and b['regular']]
            if len(banks)!=1:continue
            bank=banks[0];slots=bank['slots'];stroke=body['frame']['stroke_width']
            matching=[s for s in slots if s['point']==p['point']]
            if len(matching)!=1:continue
            slot=matching[0];length=slot['observed_length']
            comparable=[s for s in slots if abs(s['observed_length']-length)<=stroke]
            if len(comparable)<3 or len(comparable)<len(slots)*.75:
                report['rejected'].append(dict(component=cid,number=p['number'],reason='nonuniform_lead_extent'));continue
            proof=p.get('number_proof') if p['identity_basis']=='two_number_views' else p.get('name_proof')
            if not proof or not (proof.get('whole_global_components') is True and proof.get('source_pixels_modified') is False or detection_proof(proof)):continue
            number=p['number'];point=list(p['point']);pin=by_number.get(number)
            # A source identity cannot steal a location already occupied by a
            # different trusted pin. Coarse guesses outside this bank survive.
            if any(str(q['number'])!=number and math.dist(q['point'],point)<=stroke for q in old):
                report['rejected'].append(dict(component=cid,number=number,reason='existing_identity_at_contact'));continue
            if pin is None:
                if p['identity_basis']=='two_detected_source_views' and not number.isdigit():
                    report['rejected'].append(dict(component=cid,number=number,reason='alphanumeric_id_requires_model_validation'));continue
                # A nameless early insertion can suppress later complete
                # library recovery (including exposed pads). Keep it as an
                # observation until source words or verified model facts can
                # supply its function, instead of committing an empty name.
                if not p.get('name'):
                    report['rejected'].append(dict(component=cid,number=number,reason='incomplete_new_pin_identity'));continue
                pin=dict(number=number,name=p.get('name') or '',point=point)
                target.setdefault('pins',[]).append(pin);by_number[number]=pin;report['added']+=1
            else:
                if pin['point']!=point:report['moved']+=1
                pin['point']=point
                if p.get('name') and not pin.get('name'):pin['name']=p['name']
                pin.pop('direction',None)
            changed.append(dict(number=number,point=point,identity_basis=p['identity_basis']))
        if changed:
            report['updated'].append(dict(reference=cid,before=before,after=copy.deepcopy(target['pins']),evidence=changed))
    return result,report


def refresh_bank_cut_points(before,after,report,cut_points,pin_sources):
    """Preserve all unrelated cuts; insert and move identified pins atomically."""
    old=[(d['designator'],str(p['number'])) for d in before for p in d.get('pins',[])]
    if len(cut_points)!=len(old) or (pin_sources is not None and len(pin_sources)!=len(old)):
        raise ValueError('Terminal cuts are not aligned with pre-recovery pins')
    if len(set(old))!=len(old):raise ValueError('Ambiguous terminal identities')
    points=dict(zip(old,cut_points));sources={}
    if pin_sources is not None:
        for key,source in zip(old,pin_sources):
            if key!=(source['component'],str(source['pin'])):raise ValueError('Terminal source identity mismatch')
            sources[key]=source
    changed={(r['reference'],str(p['number'])) for r in report['updated'] for p in r['evidence']};new_points=[];new_sources=[]
    for body in after:
        cid=body['designator']
        for pin in body.get('pins',[]):
            key=(cid,str(pin['number']))
            if key in changed:
                new_points.append(tuple(pin['point']))
                new_sources.append(dict(component=cid,pin=key[1],point=list(pin['point'])))
            else:
                if key not in points:raise ValueError('Unreported terminal insertion')
                new_points.append(copy.deepcopy(points[key]))
                if pin_sources is not None:new_sources.append(copy.deepcopy(sources[key]))
    return new_points,new_sources if pin_sources is not None else None


def recover_terminal_banks(detections,rgb,ocr,library,*,joint_constraints=False,
                           ignore_weak_number_conflicts=False):
    from .measured_terminal_banks import observe_terminal_banks
    from .terminal_bank_identity import propose_bank_pins
    from .terminal_bank_models import observe_bank_models
    from .terminal_bank_library import resolve_bank_library
    inventory=observe_terminal_banks(rgb,detections)
    reader=getattr(ocr,'recognize_symbol_views',None)
    review=propose_bank_pins(rgb,inventory,reader)
    detect=getattr(ocr,'_read',None)
    models=observe_bank_models(rgb,inventory,library,lambda jobs:[detect(job) for job in jobs],recognizer=reader) if callable(detect) else dict(models={})
    resolved=resolve_bank_library(review,models['models'],library,inventory=inventory,joint_constraints=joint_constraints,
        ignore_weak_number_conflicts=ignore_weak_number_conflicts)
    result,report=commit_bank_pins(detections,rgb,inventory,review,resolved)
    report.update(slots=inventory['slots'],cells=review['cells'],views=review['views']+models.get('views',0),
                  proposed=len(resolved['proposals']),models=resolved['models'])
    return result,report
