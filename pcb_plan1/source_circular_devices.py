"""Recover source-owned circular devices before wire/graph extraction.

The manufacturer table supplies names only for printed numbers already read
at measured contacts. No package position or missing number is inferred.
"""
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from .part_category_facts import model_key
from .power import classify_power_label


def load_terminal_facts(path, expected_sha256):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('Terminal facts digest mismatch')
    payload=json.loads(raw)
    if set(payload)!={'schema','models'} or payload['schema']!='manufacturer-terminal-names-v1':
        raise ValueError('Terminal fact schema mismatch')
    result={}
    for item in payload['models']:
        if set(item)!={'model','manufacturer','source_url','source_table','pins'}:
            raise ValueError('Only manufacturer terminal facts allowed')
        key=model_key(item['model']); pins=item['pins']
        if (not key or key in result or not isinstance(pins,dict) or not pins
            or not all(isinstance(n,str) and n.isdigit() and isinstance(v,str) and v.strip() for n,v in pins.items())
            or not item['manufacturer'] or not item['source_url'].startswith('https://') or not item['source_table']):
            raise ValueError('Invalid terminal facts')
        result[key]=copy.deepcopy(item)
    return result


def merge_complete_circular_devices(detections, proposals, observations, terminal_facts, *, texts=()):
    """Atomically add a whole device; never overwrite existing identity/pins."""
    if len(proposals)!=len(observations):
        raise ValueError('Every source proposal requires its own observations')
    result=copy.deepcopy(detections)
    report=dict(added=[],deferred=[],withdrawn_interior_nodes=[])
    claims=Counter(p['reference'] for p in proposals)
    for proposal, observed in zip(proposals,observations):
        ref=proposal['reference']; table=terminal_facts.get(model_key(proposal['model']))
        reason=None
        if claims[ref]!=1 or any(d.get('designator')==ref for d in detections):
            reason='existing_or_duplicate_reference'
        elif table is None:
            reason='no_exact_manufacturer_terminal_table'
        elif observed['numbers'].get('deferred'):
            reason='unresolved_source_pin_numbers'
        else:
            physical=observed['contacts']['contacts']; numbers=observed['numbers']['accepted']
            by_contact={p['contact']:p for p in numbers}
            if (len(by_contact)!=len(numbers) or set(by_contact)!=set(range(len(physical)))
                or len(numbers)!=len(table['pins']) or {p['number'] for p in numbers}!=set(table['pins'])):
                reason='incomplete_or_conflicting_contact_inventory'
            elif any(p['position']!=physical[p['contact']]['position'] for p in numbers):
                reason='contact_coordinate_mismatch'
        if reason is None:
            box=proposal['bbox']
            withdrawn=[]
            for old in result:
                a=old['bbox']
                body=proposal.get('source_enclosure',{})
                centre=body.get('centre');radius=body.get('radius',0)
                tips=[pin['point'] for pin in old.get('pins',[])]
                # Geometry-ground candidates receive their emitted pin later
                # in attach_power_pins. Use their explicit measured-stage tip
                # here; an empty pin list alone grants no interior ownership.
                if (not tips and old.get('type')=='gnd' and old.get('text_anchor') is None
                    and old.get('power_tip') is not None):
                    tips=[old['power_tip']]
                # A closed, model-confirmed body with all printed pin numbers
                # owns its internal strokes. Preserve labelled power symbols
                # and all symbols whose terminals extend outside that body.
                internal=(old.get('type') in {'gnd','v'} and centre and radius>3
                    and box[0]-2<=a[0]<a[2]<=box[2]+2 and box[1]-2<=a[1]<a[3]<=box[3]+2
                    and tips and all(math.dist(tip,centre)<radius-2 for tip in tips))
                if internal:
                    labelled=any(classify_power_label(w.get('text','').strip()) is not None
                        and w.get('bbox') and a[0]-8<=sum(w['bbox'][::2])/2<=a[2]+8
                        and a[1]-8<=sum(w['bbox'][1::2])/2<=a[3]+8 for w in texts)
                    if not labelled:
                        withdrawn.append(old);continue
                overlap=max(0,min(a[2],box[2])-max(a[0],box[0]))*max(0,min(a[3],box[3])-max(a[1],box[1]))
                if overlap>0:
                    reason='existing_body_overlap';break
                if any(math.dist(pin['point'],p['position'])<=5 for pin in old.get('pins',[]) for p in numbers):
                    reason='existing_terminal_ownership';break
        if reason:
            report['deferred'].append(dict(reference=ref,reason=reason));continue
        for old in withdrawn:
            result.remove(old)
            report['withdrawn_interior_nodes'].append(dict(reference=old['designator'],owner=ref,
                reason='unlabelled_internal_strokes_of_complete_source_device'))
        pins=[dict(number=p['number'],name=table['pins'][p['number']],point=list(p['position'])) for p in numbers]
        box=list(proposal['bbox'])
        # Reference is the component identity. The verified printed part model
        # belongs to its model-name field; no separate parameter was observed.
        result.append(dict(designator=ref,type=proposal['category'],name=proposal['model'],value=None,
            bbox=box,centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],orientation='observed_circle',pins=pins,
            score=min(proposal['caption_evidence'][word]['score'] for word in ('reference_word','descriptor_word')),
            text_anchor=copy.deepcopy(proposal['caption_evidence']['reference_word']),
            source_circular_evidence=dict(proposal=copy.deepcopy(proposal),observations=copy.deepcopy(observed),
                terminal_fact=copy.deepcopy(table))))
        report['added'].append(dict(reference=ref,pins=len(pins),category=proposal['category']))
    return result,report


def recover_source_circular_devices(detections,rgb,texts,reader,category_facts,terminal_facts):
    from .circular_device_inventory import observe_circular_bodies
    from .circular_terminal_contacts import observe_circular_contacts
    from .circular_pin_numbers import read_circular_pin_numbers
    from .enclosure_caption_categories import classify_enclosure_captions
    inventory=observe_circular_bodies(rgb)
    observation=dict(bodies=inventory['bodies'],image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    captions=classify_enclosure_captions(rgb,observation,texts,reader,category_facts,semantic_model_context=True)
    measured=[]
    for p in captions['proposals']:
        contacts=observe_circular_contacts(rgb,p['source_enclosure'])
        numbers=read_circular_pin_numbers(rgb,p['source_enclosure'],contacts,reader)
        measured.append(dict(contacts=contacts,numbers=numbers))
    result,report=merge_complete_circular_devices(detections,captions['proposals'],measured,terminal_facts,texts=texts)
    report.update(inventory=inventory,captions=captions,measured=measured,
                  image_sha256=observation['image_sha256'],library_positions_used=False)
    return result,report
