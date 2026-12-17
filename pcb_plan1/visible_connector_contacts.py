"""Observed single-bank connector contacts; no number sequence or hidden names."""
from collections import Counter
import math

from .green_wire_layer import observed_red_cores
from .pin_number_column import separated_column_views
from .observed_pin_number_review import intact_number_views
from .visible_ic_pins import NUMBER


def read_connector_contacts(rgb,proposal,reader):
    report=dict(confirmed=[],rejected=[],views=0)
    if not callable(reader):return [],report
    side=proposal['connector_bank'];points=proposal['complete_leads'][side]
    if not 4<=len(points)<=256:return [],dict(report,budget_exceeded=True)
    box=proposal['bbox'];cores=observed_red_cores(rgb,[box])
    slots=[dict(side=side,point=list(p)) for p in points];rows=[];jobs=[]
    for slot in slots:
        crop=separated_column_views(rgb,box,slot,slots,cores=cores)
        intact=intact_number_views(rgb,crop) if crop is not None else None
        if intact is None:
            report['rejected'].append(dict(point=slot['point'],reason='number_glyph_not_intact'));continue
        views,proof=intact;rows.append(dict(point=slot['point'],proof=proof));jobs.extend(views)
    reads=[]
    try:
        for start in range(0,len(jobs),64):
            chunk=jobs[start:start+64];part=reader(chunk)
            if not isinstance(part,list) or len(part)!=len(chunk):raise ValueError('Connector numeral view count mismatch')
            reads.extend(part)
    except (ValueError,TypeError,RuntimeError) as error:
        report['error_type']=type(error).__name__;return [],report
    report['views']=len(jobs);proposed=[]
    for i,row in enumerate(rows):
        pair=reads[2*i:2*i+2]
        valid=all(isinstance(r,dict) and isinstance(r.get('text'),str)
                  and type(r.get('score')) in (int,float) and math.isfinite(r['score'])
                  and .99<=r['score']<=1 for r in pair)
        tokens=[r['text'].strip() for r in pair] if valid else []
        if len(tokens)!=2 or tokens[0]!=tokens[1] or NUMBER.fullmatch(tokens[0]) is None:
            report['rejected'].append(dict(point=row['point'],reason='number_not_confirmed'));continue
        proposed.append(dict(number=tokens[0],name='',point=row['point'],readings=pair,glyph_proof=row['proof']))
    occurrences=Counter(p['number'] for p in proposed)
    pins=[]
    for p in proposed:
        if occurrences[p['number']]!=1:
            report['rejected'].append(dict(number=p['number'],reason='duplicate_number'));continue
        report['confirmed'].append(p)
        pins.append({k:p[k] for k in ['number','name','point']})
    return pins,report
