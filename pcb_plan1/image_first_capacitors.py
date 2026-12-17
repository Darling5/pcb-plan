"""Opt-in image-first capacitor records, with unresolved legacy bodies retained in audit."""
import copy
from collections import Counter
from .capacitor_primitive_inventory import observe_capacitor_inventory,build_capacitor_detections
from .passive_reference_layout import propose_capacitor_layout
from .capacitor_parameter_binding import bind_capacitor_parameters


def _covers(box,plate):
    area=lambda p:max(0,p[2]-p[0])*max(0,p[3]-p[1])
    intersection=[max(box[0],plate[0]),max(box[1],plate[1]),min(box[2],plate[2]),min(box[3],plate[3])]
    return min(area(box),area(plate))>0 and area(intersection)/min(area(box),area(plate))>=.5


def merge_confirmed_capacitors(existing,observed):
    result=[];report=dict(replaced=[],added=[],unresolved_legacy=[],rejected=[])
    counts=Counter(d.get('designator') for d in existing);accepted=[]
    observed_refs=Counter(d['designator'] for d in observed)
    observed_bodies=Counter(tuple(d['primitive_evidence']['plate_bbox']) for d in observed)
    for item in observed:
        ref=item['designator'];plate=item['primitive_evidence']['plate_bbox']
        if observed_refs[ref]!=1 or observed_bodies[tuple(plate)]!=1:
            report['rejected'].append(dict(reference=ref,reason='nonexclusive_observed_identity_or_body'));continue
        if item.get('value') is None:
            report['rejected'].append(dict(reference=ref,reason='unresolved_parameter'));continue
        if counts[ref]>1 or any(d.get('designator')==ref and d.get('type')!='c' for d in existing):
            report['rejected'].append(dict(reference=ref,reason='existing_reference_conflict'));continue
        if any(d.get('type') not in ('c','gnd','v','net_input','net_output') and d.get('bbox')
               and _covers(d.get('output_bbox') or d['bbox'],plate) for d in existing):
            report['rejected'].append(dict(reference=ref,reason='protected_noncapacitor_body'));continue
        accepted.append(copy.deepcopy(item))
    refs={d['designator'] for d in accepted}
    for old in existing:
        ref=old.get('designator')
        if old.get('type')!='c':result.append(copy.deepcopy(old));continue
        if ref in refs:
            report['replaced'].append(ref);continue
        claims=[d['designator'] for d in accepted if _covers(old.get('output_bbox') or old['bbox'],
                                                        d['primitive_evidence']['plate_bbox'])]
        if claims:
            report['unresolved_legacy'].append(dict(reference=ref,claimed_by=claims,previous_record=copy.deepcopy(old)))
        else:result.append(copy.deepcopy(old))
    report['added']=[d['designator'] for d in accepted if counts[d['designator']]==0]
    result.extend(accepted)
    return result,report


def recover_image_first_capacitors(detections,texts,rgb):
    inventory=observe_capacitor_inventory(rgb)
    layout=propose_capacitor_layout(texts,[p['image_model'] for p in inventory['primitives']])
    observed,built=build_capacitor_detections(inventory,layout,texts,rgb)
    observed,parameters=bind_capacitor_parameters(observed,texts)
    result,merged=merge_confirmed_capacitors(detections,observed)
    report=dict(primitive_count=len(inventory['primitives']),layout_templates=layout['templates'],
                built=built,parameters=parameters,merge=merged,network_mutation_authorized=False)
    return result,report
