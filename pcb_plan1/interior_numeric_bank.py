"""Observe complete numeric labels inside a single-bank source frame.

Each literal ID needs two whole-word readings. All interior ink must be
accounted for. Complete-bank acceptance requires a unique ID at every lead;
optional partial observations retain verified IDs and leave other rows open.
Pin functions, component types and electrical contacts are not authorized.
"""
from collections import Counter
import hashlib
import math

import numpy as np

from .measured_terminal_banks import observe_terminal_banks
from .source_frame_verification import source_frame_masks
from .terminal_bank_words import label_components,terminal_word_views
from .visible_ic_pins import NUMBER


def observe_interior_numeric_banks(rgb,bodies,reader,*,max_contacts=256,allow_partial=False):
    if type(allow_partial) is not bool:raise ValueError('Partial numeric observations require boolean opt-in')
    if type(max_contacts) is not int or not 1<=max_contacts<=512:
        raise ValueError('Bounded numeric contact observations required')
    report=dict(image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),proposals=[],observations=[],rejected=[],deferred=[],
        views=0,complete_banks=[],partial_banks=[],source_pixels_modified=False,components_created=0,pin_functions_inferred=False,
        electrical_contacts_authorized=False,number_sequence_used=False)
    if not callable(reader):return report
    inventory=observe_terminal_banks(rgb,bodies);components=label_components(rgb)
    report['rejected'].extend(inventory['rejected']);report['deferred'].extend(inventory['deferred'])
    masks=source_frame_masks(rgb);ink=np.logical_or.reduce(list(masks.values()));jobs=[];work=[];used=0
    for body in inventory['bodies']:
        cid=body['component'];banks=body['banks']
        if (body['ink_family']!='red' or len(banks)!=1 or banks[0]['side'] not in ['left','right']
                or not banks[0]['regular'] or not 3<=len(banks[0]['slots'])<=64):
            report['rejected'].append(dict(component=cid,reason='requires_single_bounded_red_bank'));continue
        bank=banks[0];slots=bank['slots'];lengths=[s['observed_length'] for s in slots]
        if max(lengths)-min(lengths)>body['frame']['stroke_width']:
            report['rejected'].append(dict(component=cid,reason='nonuniform_source_endpoints'));continue
        if used+len(slots)>max_contacts:
            report['rejected'].append(dict(component=cid,reason='contact_budget'));continue
        used+=len(slots);rows=[]
        for slot in slots:
            # Numeric labels can be drawn inside the body. The existing whole
            # interior word observer does not erase the frame or lead pixels.
            observed=terminal_word_views(rgb,body,bank,slot,components,kind='name')
            if observed is None:break
            views,proof=observed
            rows.append(dict(point=slot['point'],views=views,proof=proof))
        if len(rows)!=len(slots):
            report['rejected'].append(dict(component=cid,reason='incomplete_interior_word_bank'));continue
        if len({tuple(r['proof']['glyph_bounds']) for r in rows})!=len(rows):
            report['rejected'].append(dict(component=cid,reason='shared_interior_word'));continue
        walls=body['frame']['walls'];left=walls['left'][1];right=walls['right'][0]
        top=walls['top'][1];bottom=walls['bottom'][0]
        coverage=np.zeros((bottom-top,right-left),bool)
        for row in rows:
            a,b,c,d=row['proof']['glyph_bounds']
            coverage[max(0,b-top):min(bottom,d)-top,max(0,a-left):min(right,c)-left]=True
        leftover=ink[top:bottom,left:right]&~coverage;marks=[]
        if leftover.any():
            yy,xx=np.nonzero(leftover);a,b=int(xx.min()),int(yy.min());c,d=int(xx.max()+1),int(yy.max()+1)
            stroke=body['frame']['stroke_width'];width=c-a;height=d-b
            # A single source-solid square near a corner is recorded as an
            # unclassified geometric mark. It supplies no ID or orientation.
            # In particular, never turn it into an assumed "first pin" label.
            solid=(len(xx)==width*height and width==height and stroke<=width<=3*stroke
                   and min(a,coverage.shape[1]-c)<=2*stroke and min(b,coverage.shape[0]-d)<=2*stroke
                   and np.all(masks['red'][top:bottom,left:right][leftover]))
            if not solid:
                report['rejected'].append(dict(component=cid,reason='unassigned_interior_ink'));continue
            marks.append(dict(kind='unclassified_solid_corner_mark',bbox=[left+a,top+b,left+c,top+d],
                              numbering_role_inferred=False))
        for row in rows:
            row['offset']=len(jobs);jobs.extend(row.pop('views'))
        work.append(dict(body=body,rows=rows,marks=marks))
    reads=[]
    try:
        for start in range(0,len(jobs),64):
            batch=jobs[start:start+64];part=reader(batch)
            if not isinstance(part,list) or len(part)!=len(batch):raise ValueError('Numeric bank reading count mismatch')
            reads.extend(part)
    except (ValueError,TypeError,RuntimeError) as error:
        report['rejected'].append(dict(reason='source_reader_failure',error_type=type(error).__name__));return report
    report['views']=len(jobs)
    for group in work:
        body=group['body'];proposed=[];credible_claims={}
        report['observations'].extend(dict(component=body['component'],point=list(row['point']),
            readings=reads[row['offset']:row['offset']+2],glyph_proof=row['proof'],geometric_marks=group['marks'])
            for row in group['rows'])
        for index,row in enumerate(group['rows']):
            pair=reads[row['offset']:row['offset']+2]
            for reading in pair:
                if (isinstance(reading,dict) and isinstance(reading.get('text'),str)
                    and NUMBER.fullmatch(reading['text'].strip()) and type(reading.get('score')) in (int,float)
                    and math.isfinite(reading['score']) and .9<=reading['score']<=1):
                    credible_claims.setdefault(reading['text'].strip(),set()).add(index)
            if any(not isinstance(r,dict) or not isinstance(r.get('text'),str) or
                   type(r.get('score')) not in (int,float) or not math.isfinite(r['score']) or not .99<=r['score']<=1 for r in pair):
                if allow_partial:continue
                break
            tokens=[r['text'].strip() for r in pair]
            if tokens[0]!=tokens[1] or NUMBER.fullmatch(tokens[0]) is None:
                if allow_partial:continue
                break
            proposed.append(dict(component=body['component'],number=tokens[0],point=list(row['point']),
                pinname=None,readings=pair,glyph_proof=row['proof'],geometric_marks=group['marks'],
                electrical_contact_authorized=False))
        if not allow_partial and len(proposed)!=len(group['rows']):
            report['rejected'].append(dict(component=body['component'],reason='complete_numeric_bank_not_confirmed'));continue
        if not allow_partial and len(Counter(p['number'] for p in proposed))!=len(proposed):
            report['rejected'].append(dict(component=body['component'],reason='duplicate_source_number'));continue
        if allow_partial:
            ambiguous={n for n,owners in credible_claims.items() if len(owners)>1}
            proposed=[p for p in proposed if p['number'] not in ambiguous]
            if ambiguous:report['rejected'].append(dict(component=body['component'],reason='conflicting_source_number',numbers=sorted(ambiguous)))
        if len(proposed)==len(group['rows']):
            report['complete_banks'].append(dict(component=body['component'],confirmed=len(proposed)))
        elif allow_partial:
            report['partial_banks'].append(dict(component=body['component'],confirmed=len(proposed),
                unresolved=len(group['rows'])-len(proposed),no_unread_ids_inferred=True))
        report['proposals'].extend(proposed)
    return report
