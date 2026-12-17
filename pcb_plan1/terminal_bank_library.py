"""Joint pin identity constraints from source-verified model and official names.

Only number/name facts are consumed. Library coordinates, board IDs and image
answers cannot enter this decoder. Proposals still need graph integration.
"""
from collections import Counter,defaultdict
import copy
import hashlib
import json
import math
import re

from .visible_ic_pins import NUMBER


def _key(text):return re.sub(r'\s+','',text).upper()


def name_ids(name,table):
    key=_key(name);exact={n for n,s in table.items() if _key(s)==key}
    if exact:return exact,'literal'
    folded={n for n,s in table.items() if _key(s).replace('0','O')==key.replace('0','O')}
    if folded:return folded,'zero_o_in_verified_table'
    # A printed alternate function and the table can differ while identifying
    # the same unique GPIO stem. Polarity signs are never discarded.
    match=re.match(r'^(P[A-Z][0-9]{1,2})(?:/|$)',key)
    if match:
        ids={n for n,s in table.items() if (m:=re.match(r'^(P[A-Z][0-9]{1,2})(?:/|$)',_key(s))) and m[1]==match[1]}
        if ids:return ids,'gpio_stem'
    return set(),'unresolved'


def corroborate_number_suffix(number, printed_suffix, point, side, anchors):
    """Require a partial numeral and full-number anchors on both sides."""
    if not (re.fullmatch(r'[1-9][0-9]', number) and
            re.fullmatch(r'[0-9]', printed_suffix) and number.endswith(printed_suffix)):
        return None
    axis = 1 if side in ('left', 'right') else 0
    lower = [row for row in anchors if row['side'] == side and row['point'][axis] < point[axis]-2]
    upper = [row for row in anchors if row['side'] == side and row['point'][axis] > point[axis]+2]
    if not lower or not upper:
        return None
    first = max(lower, key=lambda row: row['point'][axis])
    last = min(upper, key=lambda row: row['point'][axis])
    lo, hi = sorted((int(first['number']), int(last['number'])))
    if not lo < int(number) < hi:
        return None
    return {'before': first['number'], 'after': last['number'], 'printed_suffix': printed_suffix}


def _valid_model(evidence,model,review,rows):
    if evidence.get('image_sha256')!=review['image_sha256'] or evidence.get('verified') is not True:return False
    if any(r['body_bbox']!=evidence.get('body_bbox') for r in rows):return False
    reads=evidence.get('readings',[])
    return len(reads)==2 and all(isinstance(r.get('text'),str) and _key(r['text'])==_key(model)
        and type(r.get('score')) in (int,float) and math.isfinite(r['score']) and .95<=r['score']<=1 for r in reads)


def _semantic_pair(row,table):
    reads=row.get('name_readings',[])
    if len(reads)!=2:return None
    candidates=[]
    compact=lambda s:re.sub(r'[\s_]','',s).upper().replace('0','O')
    for reading in reads:
        text=reading.get('text');score=reading.get('score')
        if not isinstance(text,str) or type(score) not in (int,float) or not math.isfinite(score) or not .9<=score<=1:return None
        if _key(text) in {'NC','N/C','DNC','NO_CONNECT'}:return None
        ids,reason=name_ids(text,table)
        if not ids:
            ids={n for n,name in table.items() if compact(text)==compact(name)}
        if len(ids)!=1:return None
        candidates.append(next(iter(ids)))
    return candidates[0] if candidates[0]==candidates[1] else None


def _bank_constraint(row,number,rows,table,body):
    """Validate a name-derived ID using printed anchors and observed row order.

    This never generates an ID from order. It only checks a unique ID already
    read through the model's function-name facts. No library coordinates enter.
    """
    if body is None or body.get('bbox')!=row['body_bbox'] or not number.isdigit():return None
    banks=[b for b in body['banks'] if b['side']==row['side'] and b['regular']]
    if len(banks)!=1:return None
    bank=banks[0];axis=1 if row['side'] in {'left','right'} else 0
    slots=sorted(bank['slots'],key=lambda s:s['point'][axis]);index={tuple(s['point']):i for i,s in enumerate(slots)}
    target=index.get(tuple(row['point']))
    if target is None:return None
    claims=defaultdict(list)
    for r in rows:
        if r['confirmed_number']:claims[r['confirmed_number']].append(r)
    if number in claims:return None
    contrary=[r['text'].strip() for r in row['number_readings']
              if isinstance(r.get('text'),str) and NUMBER.fullmatch(r['text'].strip()) and r['text'].strip()!=number]
    # Contrary numeric OCR is resolved only when it duplicates an independently
    # confirmed, different contact. An unexplained conflict stays unresolved.
    if any(n not in table or len(claims.get(n,[]))!=1 or claims[n][0]['point']==row['point'] for n in contrary):return None
    anchors=[]
    for r in rows:
        n=r['confirmed_number'];name=r['strong_name'];i=index.get(tuple(r['point']))
        if r['side']!=row['side'] or i is None or not n or not n.isdigit() or len(claims[n])!=1 or not name:continue
        if n in name_ids(name,table)[0]:anchors.append((i,int(n),n))
    lower=[a for a in anchors if a[0]<target];upper=[a for a in anchors if a[0]>target]
    if not lower or not upper:return None
    a=max(lower);b=min(upper);value=int(number)
    if a[1]==b[1] or (value-a[1])*(b[0]-a[0])!=(target-a[0])*(b[1]-a[1]):return None
    return dict(lower=dict(slot=a[0],number=a[2]),upper=dict(slot=b[0],number=b[2]),
                observed_slot=target,number_from_name=number,displaced_duplicate_readings=contrary,
                library_positions_used=False,confidence_renormalized=False)


def resolve_bank_library(review,model_evidence,library,*,inventory=None,joint_constraints=False,
                         ignore_weak_number_conflicts=False):
    if type(joint_constraints) is not bool:raise ValueError('Joint bank constraints require boolean opt-in')
    if type(ignore_weak_number_conflicts) is not bool:raise ValueError('Weak numeric conflict policy requires boolean opt-in')
    result=dict(proposals=[],rejected=[],models=[],identities_committed=False,electrical_changes=False)
    rows_by=defaultdict(list)
    for r in review['observations']:rows_by[r['component']].append(r)
    original={(r['component'],r['side'],tuple(r['point'])):r for r in review['proposals']}
    proposals=[]
    bodies={b['component']:b for b in (inventory or {}).get('bodies',[])}
    for cid,rows in rows_by.items():
        evidence=model_evidence.get(cid,{});model=evidence.get('model');table=library.get(model,{}) if isinstance(model,str) else {}
        valid=bool(table) and _valid_model(evidence,model,review,rows);anchors=[];conflicts=[]
        if valid:
            for row in rows:
                number,name=row['confirmed_number'],row['strong_name']
                if not number or not name:continue
                ids,reason=name_ids(name,table)
                if number in ids:anchors.append((number,_key(name)))
                elif ids:conflicts.append(dict(number=number,name=name,table_numbers=sorted(ids)))
            valid=(len({a for a,_ in anchors})>=2 and len({b for _,b in anchors})>=2 and not conflicts)
        result['models'].append(dict(component=cid,model=model,accepted=valid,anchors=anchors,conflicts=conflicts,
            pin_fact_sha256=hashlib.sha256(json.dumps(table,sort_keys=True).encode()).hexdigest() if table else None,
            library_positions_used=False))
        for row in rows:
            cell=(cid,row['side'],tuple(row['point']));base=original.get(cell)
            if base is not None:
                proposal=dict(base,identity_basis='two_number_views')
                if valid and not proposal.get('name') and table.get(proposal['number']):
                    proposal.update(name=table[proposal['number']],name_basis='verified_model_pin_fact',model=model)
                proposals.append(proposal);continue
            if valid and joint_constraints and not row['confirmed_number']:
                number=_semantic_pair(row,table)
                evidence=_bank_constraint(row,number,rows,table,bodies.get(cid)) if number else None
                if evidence:
                    proposals.append(dict(copy.deepcopy(row),number=number,name=table[number],model=model,
                        identity_basis='joint_source_name_bank_constraints',name_basis='verified_model_pin_fact',
                        bank_constraint_evidence=evidence,source_name_readings=copy.deepcopy(row['name_readings'])))
                    continue
            if not valid or not row['strong_name'] or _key(row['strong_name']) in {'NC','N/C','DNC','NO_CONNECT'}:continue
            ids,reason=name_ids(row['strong_name'],table)
            if len(ids)!=1:continue
            number=next(iter(ids))
            if NUMBER.fullmatch(number) is None:continue
            # A nearly random recognizer output is not contradictory source
            # evidence. Under explicit opt-in, only credible numeric readings
            # can veto a separately verified model plus two strong name views.
            observed=[r['text'].strip() for r in row['number_readings'] if isinstance(r.get('text'),str)
                and NUMBER.fullmatch(r['text'].strip()) and (not ignore_weak_number_conflicts or
                    type(r.get('score')) in (int,float) and math.isfinite(r['score']) and .9<=r['score']<=1)]
            if observed and number not in observed:
                result['rejected'].append(dict(component=cid,point=row['point'],reason='number_name_conflict',source_numbers=observed,table_number=number));continue
            canonical=table[number] if reason=='zero_o_in_verified_table' else row['strong_name']
            proposals.append(dict(copy.deepcopy(row),number=number,name=canonical,source_name=row['strong_name'],model=model,
                identity_basis='source_verified_model_unique_name',name_resolution=reason))
    counts=Counter((p['component'],p['number']) for p in proposals)
    for p in proposals:
        if counts[p['component'],p['number']]==1:result['proposals'].append(p)
        else:result['rejected'].append(dict(component=p['component'],number=p['number'],reason='duplicate_identity'))
    return result
