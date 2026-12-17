"""Bounded number/name transactions from whole original terminal words."""
import copy
import math
import re
from collections import defaultdict

import numpy as np

from .oriented_pin_review import rotate_box
from .partial_pin_review import lead_slots,pin_side
from .pin_number_column import uniquely_owned_slots
from .pin_number_identity import apply_number_changes
from .power import _red_mask
from .source_terminal_glyphs import terminal_glyph_views,terminal_name_views
from .visible_ic_pins import NUMBER
from .terminal_word_transactions import apply_terminal_words,independent_transactions


def _agree(pair,threshold):
    if len(pair)!=2 or any(not isinstance(r,dict) or not isinstance(r.get('text'),str)
            or type(r.get('score')) not in (int,float) or not math.isfinite(r['score'])
            or not threshold<=r['score']<=1 for r in pair):return None
    words=[r['text'].strip() for r in pair]
    return words[0] if words[0] and words[0]==words[1] else None


def review_measured_terminal_ids(output,rgb,origin,reader,*,max_observations=128,max_changes=64,allow_name_updates=False):
    if type(allow_name_updates) is not bool:raise ValueError('Measured terminal name updates require boolean opt-in')
    for value,limit in [(max_observations,256),(max_changes,128)]:
        if type(value) is not int or not 1<=value<=limit:raise ValueError('Bounded terminal identity budgets required')
    report=dict(changes=[],rejected=[],deferred=[],observations=0,views=0)
    if not callable(reader) or origin!=rgb.shape[0]:return output,report
    height,width=rgb.shape[:2];red=_red_mask(rgb);images={0:rgb};rows=[];jobs=[]
    for cid,component in output['components'].items():
        if component['type']!='box':continue
        a,b,c,d=component['bbox'];box=[a,height-d,c,height-b]
        pins=output['pins'].get(cid,{})
        slots=lead_slots(dict(bbox=box),red,require_complete=True)
        owned=uniquely_owned_slots(slots,{k:[p['point']['x'],height-p['point']['y']] for k,p in pins.items()})
        for key,slot in owned.items():
            literal=pins[key].get('pinname','')
            if not literal or literal.upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:continue
            for turn in ((0,) if slot['side'] in ('left','right') else (1,3)):
                if len(rows)>=max_observations:
                    report['deferred'].append(dict(component=cid,pin=key,reason='observation_budget'));continue
                if turn not in images:images[turn]=np.ascontiguousarray(np.rot90(rgb,turn))
                image=images[turn];body=rotate_box(box,width,height,turn)
                def transform(s):
                    x,y=s['point'];point=rotate_box([x,y,x,y],width,height,turn)[:2]
                    return dict(point=point,side=pin_side(point,body))
                rotated=transform(slot);siblings=[transform(s) for s in slots]
                number=terminal_glyph_views(image,body,rotated,siblings)
                name=terminal_name_views(image,body,rotated,siblings) if number else None
                if number is None or name is None:continue
                number_views,number_proof=number;name_views,name_proof=name
                if allow_name_updates:
                    opposite='right' if rotated['side']=='left' else 'left'
                    if any(s['side']==opposite for s in siblings):
                        # Two opposing names can merge into one confident OCR
                        # word. Reject a cross-body crop, never cut its glyphs.
                        middle=(body[0]+body[2])/2
                        ga,_,gc,_=name_proof['glyph_bounds']
                        if (rotated['side']=='left' and gc>=middle or
                                rotated['side']=='right' and ga<=middle):continue
                rows.append(dict(component=cid,old=key.removeprefix('pin_'),turn=turn,
                    pin_snapshot=copy.deepcopy(pins[key]),number_proof=number_proof,name_proof=name_proof,
                    offset=len(jobs)))
                jobs.extend(number_views+name_views)
    report['observations']=len(rows);report['views']=len(jobs)
    try:
        readings=[]
        for start in range(0,len(jobs),64):
            batch=jobs[start:start+64];part=reader(batch)
            if not isinstance(part,list) or len(part)!=len(batch):raise ValueError('Terminal word result count mismatch')
            readings.extend(part)
    except (ValueError,TypeError,RuntimeError) as error:
        report['rejected'].append(dict(reason='reader_failure',error_type=type(error).__name__));return output,report
    by_pin=defaultdict(list)
    for row in rows:
        offset=row['offset'];number_pair=readings[offset:offset+2];name_pair=readings[offset+2:offset+4]
        target=_agree(number_pair,.99);name=_agree(name_pair,.9)
        if target is None or NUMBER.fullmatch(target) is None or name is None:continue
        old_name=row['pin_snapshot']['pinname'];observed_name=old_name
        if name!=old_name:
            if not allow_name_updates:continue
            # Keep existing serialization/negation when the plain printed word
            # agrees. The source crop cannot authorize deleting an overbar.
            rendered=lambda s:re.sub(r'[_{}\s]','',s).removeprefix('~')
            if rendered(name)==rendered(old_name):pass
            elif '~' in name or '~' in old_name:continue
            elif _agree(name_pair,.99) is None:continue
            else:observed_name=name
        if target==row['old'] and observed_name==old_name:continue
        by_pin[row['component'],row['old']].append(dict(row,number=target,observed_name=observed_name,
            number_readings=number_pair,name_readings=name_pair))
    groups=defaultdict(list)
    for (cid,old),options in by_pin.items():
        if len({(r['number'],r['observed_name']) for r in options})!=1:
            report['rejected'].append(dict(component=cid,old=old,reason='orientation_conflict'));continue
        if sum(map(len,groups.values()))>=max_changes:
            report['deferred'].append(dict(component=cid,old=old,reason='change_budget'));continue
        groups[cid].append(options[0])
    result=output
    for cid,proposals in groups.items():
        for batch in independent_transactions(proposals) if allow_name_updates else [proposals]:
            if allow_name_updates:changed,reason=apply_terminal_words(result,batch)
            else:changed,reason=apply_number_changes(result,batch,allow_source_labels=True,allow_target_labels=True)
            if reason:report['rejected'].append(dict(component=cid,reason=reason))
            else:result=changed;report['changes'].extend(batch)
    return result,report
