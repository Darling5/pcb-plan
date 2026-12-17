"""Separate observed lead runs from short glyph strokes at a frame wall.

This proposes geometry only. No pin number, name, missing point, component
identity, or net membership is inferred from regular spacing.
"""
import statistics


def _groups(body, bank):
    stroke=body['frame']['stroke_width'];slots=bank['slots']
    axis=1 if bank['side'] in ('left','right') else 0
    # A glyph touching the wall can form a short apparent lead. Cluster the
    # measured ends rather than trusting every connected row as a contact.
    sets={frozenset(i for i,s in enumerate(slots)
                    if abs(s['point'][1-axis]-anchor['point'][1-axis])<=stroke)
          for anchor in slots}
    sets=[g for g in sets if len(g)>=3 and not any(g<h for h in sets)]
    result=[]
    for group in sets:
        selected=sorted((slots[i] for i in group),key=lambda s:s['point'][axis])
        gaps=[b['point'][axis]-a['point'][axis] for a,b in zip(selected,selected[1:])]
        pitch=statistics.median(gaps)
        if pitch<3*stroke or any(abs(g-pitch)>max(stroke,.1*pitch) for g in gaps):continue
        result.append(dict(side=bank['side'],slots=selected,pitch=pitch,regular=True,
                           geometry_only=True,source_slots_retained=True))
    return result


def propose_aligned_dual_banks(body):
    """Require a unique complete pair of measured, aligned red banks."""
    reject=lambda reason:dict(accepted=False,reason=reason,banks=[],identities_inferred=False,
                               electrical_contacts_authorized=False)
    if body.get('ink_family')!='red':return reject('requires_bounded_red_stubs')
    sides={s:[b for b in body['banks'] if b['side']==s] for s in ('left','right')}
    if any(len(v)!=1 for v in sides.values()):return reject('requires_two_lateral_banks')
    if any(b['slots'] for b in body['banks'] if b['side'] not in sides):return reject('additional_bank')
    stroke=body['frame']['stroke_width'];pairs=[]
    for left in _groups(body,sides['left'][0]):
        for right in _groups(body,sides['right'][0]):
            if len(left['slots'])!=len(right['slots']):continue
            if len(left['slots'])>64:continue
            if any(abs(a['point'][1]-b['point'][1])>stroke for a,b in zip(left['slots'],right['slots'])):continue
            pairs.append([left,right])
    if len(pairs)!=1:return reject('ambiguous_or_unaligned_bank_pair')
    chosen=pairs[0]
    # Every discarded run must be shorter than the retained bank's physical
    # stubs. A longer unexplained run is not silently reclassified as text.
    for bank in chosen:
        selected={tuple(s['point']) for s in bank['slots']}
        minimum=min(s['observed_length'] for s in bank['slots'])
        original=sides[bank['side']][0]
        if any(tuple(s['point']) not in selected and s['observed_length']>=minimum-stroke
               for s in original['slots']):return reject('unexplained_outer_endpoint')
    return dict(accepted=True,banks=chosen,identities_inferred=False,
                electrical_contacts_authorized=False,points_created=0,
                excluded_short_runs=sum(len(b['slots']) for b in body['banks'])-
                                    sum(len(b['slots']) for b in chosen))


def recover_aligned_numbered_connectors(detections,rgb,reader,*,pin_name_policy,max_contacts=256):
    """Experimental literal-label policy for empty narrow connector symbols.

    Each emitted number comes from two intact source views. A visible number
    is also used as the connector label only under the explicit experimental
    policy; this is not a verified hidden function name. Existing pins survive.
    """
    import copy
    import re
    from collections import Counter
    from .measured_terminal_banks import observe_terminal_banks
    from .terminal_bank_words import label_components
    from .visible_connector_contacts import read_connector_contacts
    if pin_name_policy!='visible_number_unverified':raise ValueError('Explicit literal connector label policy required')
    if type(max_contacts) is not int or not 8<=max_contacts<=512:raise ValueError('Bounded contact budget required')
    result=copy.deepcopy(detections)
    report=dict(updated=[],rejected=[],added=0,moved=0,views=0,pin_names_verified=False,
                pin_name_policy=pin_name_policy,number_sequence_used=False)
    if not callable(reader):return result,report
    references=Counter(d.get('designator') for d in detections)
    candidates=[]
    for d in detections:
        cid=d.get('designator','');a,b,c,e=d['bbox']
        if d.get('type')!='box' or d.get('pins') or references[cid]!=1:continue
        if re.fullmatch(r'(?:J|CN|P)[0-9]+[A-Z]?',cid) is None or c<=a or e-b<4*(c-a):continue
        candidates.append(d)
    if len(candidates)>16:
        report['rejected'].append(dict(reason='body_budget'));return result,report
    inventory=observe_terminal_banks(rgb,candidates);components=None;used=0
    for body in inventory['bodies']:
        cid=body['component'];geometry=propose_aligned_dual_banks(body)
        if not geometry['accepted']:
            report['rejected'].append(dict(component=cid,reason=geometry['reason']));continue
        banks=geometry['banks'];count=sum(len(b['slots']) for b in banks)
        if used+count>max_contacts:
            report['rejected'].append(dict(component=cid,reason='contact_budget'));continue
        used+=count
        # Numeric labels alone cannot replace functional captions inside an
        # IC or connector. Whole global ink components avoid crop fragments.
        if components is None:components=label_components(rgb)
        walls=body['frame']['walls'];pitch=min(b['pitch'] for b in banks)
        internal=[p for p in components if walls['left'][1]<p['bbox'][0]<p['bbox'][2]<walls['right'][0]
                  and walls['top'][1]<p['bbox'][1]<p['bbox'][3]<walls['bottom'][0]
                  and 3<=p['bbox'][3]-p['bbox'][1]<=1.25*pitch and p['area']>=3]
        if internal:
            report['rejected'].append(dict(component=cid,reason='interior_caption_ink'));continue
        proposed=[];evidence=[];side_counts=[]
        for bank in banks:
            proposal=dict(bbox=body['bbox'],connector_bank=bank['side'],
                          complete_leads={bank['side']:[s['point'] for s in bank['slots']]})
            pins,review=read_connector_contacts(rgb,proposal,reader)
            report['views']+=review['views'];side_counts.append(len(pins))
            proposed.extend(pins);evidence.extend(review['confirmed'])
        if min(side_counts)<2 or len({p['number'] for p in proposed})!=len(proposed):
            report['rejected'].append(dict(component=cid,reason='incomplete_or_duplicate_source_ids'));continue
        if any(re.fullmatch(r'[0-9]{1,4}',p['number']) is None for p in proposed):
            report['rejected'].append(dict(component=cid,reason='non_numeric_connector_labels'));continue
        target=next(d for d in result if d['designator']==cid)
        target['pins']=[dict(p,name=p['number']) for p in proposed]
        report['added']+=len(proposed)
        report['updated'].append(dict(reference=cid,before=[],after=copy.deepcopy(target['pins']),
            geometry_slots=count,excluded_short_runs=geometry['excluded_short_runs'],
            evidence=[dict(number=p['number'],point=list(p['point']),identity_basis='two_intact_number_views',
                           readings=p['readings'],glyph_proof=p['glyph_proof']) for p in evidence]))
    return result,report
