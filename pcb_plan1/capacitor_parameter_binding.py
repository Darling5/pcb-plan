"""Bind literal capacitance fields to image-owned reference records.

Voltage ratings alone are not capacitance. Ambiguous fields or shared text
spans stay unresolved; no unit normalization, catalogue lookup or net inference.
"""
import copy
import math
import re
from collections import Counter
from .segment import split_designator
from .passive_values import is_capacitance_value

_NUMBER=r'(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)'
_SHORT=re.compile(r'(?:'+_NUMBER+r'\s*[pnumµμ]F?|[0-9]+[pnumµμ][0-9]+F?)'
                  r'(?:\s*/\s*'+_NUMBER+r'\s*V)?',re.IGNORECASE)


def is_capacitance_literal(text):
    return isinstance(text,str) and bool(is_capacitance_value(text) or _SHORT.fullmatch(text.strip()))


def withdraw_invalid_capacitor_parameters(detections, *, allow_code=False):
    """A typed field must stay typed even when a later nearest-word stage fills it."""
    if type(allow_code) is not bool:raise ValueError('Numeric capacitance code policy must be boolean')
    result=copy.deepcopy(detections);withdrawn=[]
    for item in result:
        value=item.get('value')
        if item.get('type')!='c' or value is None:continue
        if is_capacitance_literal(value) or is_capacitance_value(value,allow_code=allow_code):continue
        withdrawn.append(dict(reference=item.get('designator'),literal=value,
                              reason='not_a_capacitance_parameter'))
        item['value']=None
        item.pop('capacitor_parameter_evidence',None)
    return result,dict(withdrawn=withdrawn)


def confirmed_measured_capacitor(item):
    """A confirmed literal reference plus two retained observed terminals."""
    from .small_reference_words import confirmed_reference_score
    if item.get('type')!='c' or item.get('visible_passive_pins') is not True:return False
    score=confirmed_reference_score(item.get('text_anchor') or {})
    pins=item.get('pins',[])
    if score is None or score<.95 or len(pins)!=2:return False
    points=[p.get('point') for p in pins]
    if any(not isinstance(p,(list,tuple)) or len(p)!=2 or any(
        type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in points):return False
    return math.dist(*points)>0


def bind_confirmed_capacitor_parameters(detections,texts):
    """Use all neighboring owners, committing only confirmed measured parts."""
    candidate,review=bind_capacitor_parameters(detections,texts)
    result=copy.deepcopy(detections);accepted=[]
    for index,item in enumerate(detections):
        if (item.get('value') is not None or not confirmed_measured_capacitor(item)
                or candidate[index].get('value') is None):continue
        result[index]['value']=candidate[index]['value']
        result[index]['capacitor_parameter_evidence']=copy.deepcopy(candidate[index]['capacitor_parameter_evidence'])
        accepted.append(item['designator'])
    return result,dict(bound=[r for r in review['bound'] if r['reference'] in accepted],
                       unresolved=review['unresolved'],network_mutation_authorized=False)


def bind_capacitor_parameters(detections,texts):
    result=copy.deepcopy(detections)
    report=dict(bound=[],unresolved=[],network_mutation_authorized=False)
    if len(detections)>128 or len(texts)>4096:
        report['unresolved'].append(dict(reason='parameter_inventory_budget'));return result,report
    candidates={}
    for i,item in enumerate(detections):
        if item.get('type')!='c' or item.get('value') is not None:continue
        ref=item.get('designator');anchor=item.get('text_anchor') or {};box=anchor.get('bbox')
        if not box or split_designator(anchor.get('text'))[0]!=ref:
            report['unresolved'].append(dict(reference=ref,reason='missing_literal_reference_anchor'));continue
        a,b,c,d=box;height=d-b;cx=(a+c)/2;cy=(b+d)/2
        if height<=0:continue
        own=[];_,tail=split_designator(anchor.get('text'))
        if is_capacitance_literal(tail):
            own.append(dict(source=('joined',ref),literal=tail,bbox=list(box),kind='joined_reference_span'))
        for j,text in enumerate(texts):
            value=text.get('text');score=text.get('score',0);bbox=text.get('bbox')
            if (not is_capacitance_literal(value) or type(score) not in (int,float)
                    or not math.isfinite(score) or not .9<=score<=1 or not bbox):continue
            x1,y1,x2,y2=bbox;vx=(x1+x2)/2;vy=(y1+y2)/2
            # A separate field must occupy this reference's text column and
            # the next two local text rows. The body is never a distance anchor.
            if (abs(vx-cx)>max((c-a)/2,.75*height) or vy-cy<.5*height
                    or not -.5*height<=y1-d<=2*height):continue
            own.append(dict(source=('ocr',j),literal=value.strip(),bbox=list(bbox),kind='typed_capacitance_span'))
        candidates[i]=own
    claims=Counter(c['source'] for values in candidates.values() for c in values)
    for i,values in candidates.items():
        ref=detections[i]['designator']
        if len(values)!=1:
            report['unresolved'].append(dict(reference=ref,reason='missing_or_multiple_capacitance_fields',
                                            candidate_count=len(values)));continue
        value=values[0]
        if claims[value['source']]!=1:
            report['unresolved'].append(dict(reference=ref,reason='shared_parameter_span'));continue
        result[i]['value']=value['literal']
        result[i]['capacitor_parameter_evidence']=dict(literal=value['literal'],bbox=list(value['bbox']),kind=value['kind'])
        report['bound'].append(dict(reference=ref,literal=value['literal'],bbox=value['bbox'],kind=value['kind']))
    return result,report
