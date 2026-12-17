"""Build name-only review evidence from measured OCR rows and vendor facts."""
import copy
import re
import math

from .pin_name_context import checked_table


def _confusable(left, right):
    if len(left) != len(right):
        return False
    groups = (set('0O'), set('1Il'))
    return all(a == b or any(a in g and b in g for g in groups)
               for a, b in zip(left, right))


def build_vendor_name_evidence(model, package, number_readings, name_readings,
                               table, *, local_checks_passed=False, one_strong_name=False):
    """Never infer numbers, package, coordinates, or wires from a pin table."""
    if type(one_strong_name) is not bool or local_checks_passed is not True or not isinstance(table, dict):
        return None
    official=(table.get('origin')=='official_component_library' and checked_table(table)
              and package==table.get('package'))
    if (not (table.get('origin') == 'manufacturer_datasheet' or official)
            or model not in table.get('model_aliases', [])
            or not isinstance(package, str) or not package
            or not isinstance(table.get('source_url'), str)
            or not table['source_url'].startswith('https://')):
        return None
    if not isinstance(number_readings, list) or len(number_readings) != 2:
        return None
    for row in number_readings:
        if (not isinstance(row, dict) or not isinstance(row.get('text'), str)
                or type(row.get('score')) not in (int, float)
                or not .9 <= row['score'] <= 1):
            return None
    number = number_readings[0]['text'].strip()
    if number != number_readings[1]['text'].strip() or not re.fullmatch(r'[A-Za-z]*[0-9]+', number):
        return None
    pins = table.get('pins', {})
    if not isinstance(pins, dict) or number not in pins:
        return None
    canonical = pins[number]
    aliases = table.get('comparison_aliases', {}).get(canonical, [])
    if not isinstance(canonical, str) or not isinstance(aliases, list):
        return None
    candidates = [canonical]+aliases
    if any(not isinstance(s, str) or not 1 <= len(s) <= 80 for s in candidates):
        return None
    if not isinstance(name_readings, list) or not 1 <= len(name_readings) <= 8:
        return None
    readings = [];scores=[]
    for row in name_readings:
        if (not isinstance(row, dict) or not isinstance(row.get('text'), str)
                or type(row.get('score')) not in (int, float)
                or not math.isfinite(row['score']) or not 0 <= row['score'] <= 1
                or not one_strong_name and row['score']<.9):
            return None
        readings.append(row['text'].strip())
        scores.append(row['score'])
    if one_strong_name and (len(scores)!=2 or max(scores)<.9):return None
    # Only visually confusable vendor spellings are eligible. A table alone
    # cannot turn an unrelated word or an absent glyph into a pin name.
    allowed = sorted({c for c in candidates if all(_confusable(r, c) for r in readings)})
    if not allowed:
        return None
    evidence=dict(model=model, package=package, pin_number=number,
                allowed_names=allowed, readings=readings, pin_table=dict(pins),
                source_refs=[dict(origin=table['origin'],url=table['source_url'])],
                local_checks_passed=True)
    if one_strong_name:
        evidence.update(name_reading_scores=scores,
            name_confidence_policy='one_strong_confusable_view_with_verified_model_table_neighbors')
    return evidence


def review_vendor_word_conflicts(detections, word_reviews, tables, adjudicate, *, max_reviews=8):
    """Apply bounded name adjudication only at the original measured slot."""
    result = copy.deepcopy(detections)
    report = dict(reviews=[], added=[], renamed=[], api_calls=0)
    if type(max_reviews) is not int or not 0 <= max_reviews <= 8:
        raise ValueError('Bounded vendor review required')
    if not callable(adjudicate):
        return result, report
    seen = set()
    for review in word_reviews:
        owners = [d for d in result if d.get('designator') == review.get('reference')]
        if len(owners) != 1:
            continue
        item = owners[0]
        models = [t for t in tables if item.get('name') in t.get('model_aliases', [])]
        if len(models) != 1:
            continue
        table = models[0]
        slots = item.get('achromatic_ic_evidence', {}).get('slots', {})
        points = {tuple(p) for side in ('left', 'right') for p in slots.get(side, [])}
        for row in review.get('detail', {}).get('rejected', []):
            readings = row.get('readings', [])
            point = tuple(row.get('point', []))
            key = (item['designator'], point)
            if len(readings) != 4 or point not in points or key in seen:
                continue
            package = table.get('packages', {}).get(item.get('name'), table.get('package'))
            evidence = build_vendor_name_evidence(item.get('name'), package,
                readings[:2], readings[2:], table, local_checks_passed=True)
            if evidence is None:
                continue
            number = evidence['pin_number']
            old = [p for p in item['pins'] if tuple(p['point']) == point]
            if (len(old) > 1 or old and (old[0]['number'] != number or
                    not any(_confusable(old[0]['name'], n) for n in evidence['allowed_names']))
                    or any(p['number'] == number and tuple(p['point']) != point for p in item['pins'])):
                continue
            if len(report['reviews']) >= max_reviews:
                return result, report
            seen.add(key)
            try:
                decision = adjudicate(copy.deepcopy(evidence))
            except Exception as exc:
                decision = dict(decision='abstain', reason='review_failed', error_type=type(exc).__name__)
            if not isinstance(decision, dict):
                decision = dict(decision='abstain', reason='invalid_review_result')
            report['reviews'].append(dict(reference=item['designator'],number=number,
                                           point=list(point),result=copy.deepcopy(decision)))
            calls = decision.get('api_calls', 0)
            if type(calls) is int and calls >= 0:
                report['api_calls'] += calls
            if decision.get('decision') != 'accept' or decision.get('name') not in evidence['allowed_names']:
                continue
            name = decision['name']
            if old:
                previous = old[0]['name']
                old[0]['name'] = name
                report['renamed'].append(dict(reference=item['designator'],number=number,
                                              before=previous,after=name,point=list(point)))
            else:
                pin = dict(number=number,name=name,point=list(point))
                item['pins'].append(pin)
                report['added'].append(dict(reference=item['designator'],pin=copy.deepcopy(pin)))
                evidence_record = item['achromatic_ic_evidence']
                evidence_record['unresolved'] = [p for p in evidence_record.get('unresolved', [])
                                                if tuple(p['point']) != point]
    return result, report


def review_red_word_conflicts(detections,rgb,word_reviews,model_proofs,tables,adjudicate,
                             *,max_reviews=8):
    """Adjudicate only fresh words at complete red leads with confirmed models.

    A table supplies name candidates, never lead coordinates or missing digits.
    Adjacent fresh readings must support the same model/package pin table.
    """
    from .power import _red_mask
    from .visible_ic_pins import _horizontal_leads
    from .segment import _rectangle_red_coverage
    from .owned_model_words import model_word_role,opposite_face_role
    result=copy.deepcopy(detections)
    report=dict(reviews=[],added=[],renamed=[],api_calls=0,rejected=[])
    if type(max_reviews) is not int or not 0<=max_reviews<=8:
        raise ValueError('Bounded red word review required')
    if not callable(adjudicate):return result,report
    red=_red_mask(rgb);seen=set()
    proofs=[p for p in model_proofs if isinstance(p,dict)]
    bodies=[d for d in result if d.get('type')=='box' and _rectangle_red_coverage(red,d['bbox'])>=.95]
    def owned_proof(proof,item):
        for e in proof.get('evidence',[]):
            bounds=e.get('bbox')
            if (not isinstance(bounds,list) or len(bounds)!=4 or
                    not all(type(v) in (int,float) and math.isfinite(v) for v in bounds)):
                return False
            text=dict(text=item['name'],bbox=bounds,score=.9)
            owners=[d for d in bodies if model_word_role(text,d,bodies) or
                    opposite_face_role(text,d,bodies,(),confirm_existing=True)]
            if len(owners)!=1 or owners[0] is not item:return False
        return True
    for review in word_reviews:
        ref=review.get('component')
        owners=[d for d in result if d.get('type')=='box' and d.get('designator')==ref]
        if len(owners)!=1:continue
        item=owners[0];model=item.get('name')
        models=[t for t in tables if model in t.get('model_aliases',[]) and checked_table(t)]
        if len(models)!=1 or _rectangle_red_coverage(red,item['bbox'])<.95:continue
        confirmed=[p for p in proofs if p.get('reference')==ref and p.get('after')==model]
        if not confirmed or not all(p.get('evidence') and all(
                len(e.get('readings',[]))==2 and all(
                    isinstance(r,dict) and r.get('text','').strip()==model
                    and type(r.get('score')) in (int,float) and math.isfinite(r['score'])
                    and .9<=r['score']<=1 for r in e['readings']) for e in p['evidence'])
                for p in confirmed) or not all(owned_proof(p,item) for p in confirmed):continue
        table=models[0]
        slots={tuple(p) for side in ('left','right') for p in
               _horizontal_leads(red,item['bbox'],side,require_complete=True)}
        # These are raw local OCR observations, not library-derived emitted pins.
        neighbors=review.get('confirmed_words',[])
        levels=sorted({p[1] for p in slots})
        gaps=[b-a for a,b in zip(levels,levels[1:]) if b-a>2]
        if not gaps:continue
        context_radius=4*min(gaps)
        for row in review.get('rejected',[]):
            readings=row.get('readings',[]);point=tuple(row.get('point',[]))
            if len(readings)!=4 or point not in slots or (ref,point) in seen:continue
            old=[p for p in item.get('pins',[]) if tuple(p.get('point',[]))==point]
            if len(old)>1:continue
            evidence=build_vendor_name_evidence(model,table.get('package'),readings[:2],
                readings[2:],table,local_checks_passed=True,one_strong_name=True)
            if evidence is None:continue
            if (len(set(evidence['readings']))<2 or not any(
                    name in evidence['readings'] for name in evidence['allowed_names'])):continue
            number=evidence['pin_number']
            if (old and (old[0]['number']!=number or old[0]['name'] not in evidence['readings'])
                    or any(p['number']==number and tuple(p['point'])!=point for p in item.get('pins',[]))):continue
            nearby=sorted((p for p in neighbors if tuple(p.get('point',[]))!=point
                           and tuple(p.get('point',[])) in slots
                           and math.dist(p['point'],point)<=context_radius),
                          key=lambda p:math.dist(p['point'],point))[:4]
            context=[]
            for neighbor in nearby:
                expected=table.get('pins',{}).get(neighbor.get('number'))
                raw=neighbor.get('readings',[])
                if not expected or len(raw)!=4:continue
                # Confirm adjacent identities and their fresh view confidence.
                strong=all(type(r.get('score')) in (int,float) and math.isfinite(r['score'])
                           and .9<=r['score']<=1 for r in raw)
                digits=[str(r.get('text','')).strip() for r in raw[:2]]
                names=[str(r.get('text','')).strip() for r in raw[2:]]
                expected_base=expected.replace('_','')
                supports=strong and digits==[neighbor['number']]*2 and all(
                    name.replace('_','')==expected_base or name.startswith(expected+'/')
                    or name.startswith(expected+'-') for name in names)
                context.append(dict(pin_number=neighbor['number'],readings=names,
                                    table_name=expected,agreement=supports))
            if len(context)<2 or not all(c['agreement'] for c in context):
                report['rejected'].append(dict(reference=ref,point=list(point),reason='neighbor_evidence_missing_or_conflicting'))
                continue
            evidence['neighbors']=context
            evidence['source_refs']=[dict(origin=table['origin'],url=table.get('source_url'),
                                          sha256=table['reference_sha256'])]
            if len(report['reviews'])>=max_reviews:return result,report
            seen.add((ref,point))
            try:decision=adjudicate(copy.deepcopy(evidence))
            except Exception as exc:decision=dict(decision='abstain',reason='review_failed',error_type=type(exc).__name__)
            if not isinstance(decision,dict):decision=dict(decision='abstain',reason='invalid_review_result')
            calls=decision.get('api_calls',0)
            if type(calls) is int and calls>=0:report['api_calls']+=calls
            report['reviews'].append(dict(reference=ref,number=number,point=list(point),result=copy.deepcopy(decision)))
            if decision.get('decision')!='accept' or decision.get('name') not in evidence['allowed_names']:continue
            if old:
                previous=old[0]['name'];old[0]['name']=decision['name']
                if previous!=old[0]['name']:report['renamed'].append(dict(reference=ref,
                    number=number,before=previous,after=old[0]['name'],point=list(point)))
                continue
            pin=dict(number=number,name=decision['name'],point=list(point))
            item.setdefault('pins',[]).append(pin)
            report['added'].append(dict(reference=ref,pin=copy.deepcopy(pin)))
    return result,report
