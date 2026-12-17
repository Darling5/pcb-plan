"""Bounded number/name rereads from intact, individually owned source glyphs.

No symbol library, GT, filename or character-substitution rules are consulted.
Unrelated components cannot cancel one another's verified transactions.
"""
import copy
import hashlib
import math
from collections import defaultdict

import cv2

from .green_wire_layer import observed_red_cores
from .partial_pin_review import lead_slots
from .pin_number_column import separated_column_views, uniquely_owned_slots
from .pin_bank_numbers import agreed_number
from .pin_number_identity import apply_number_changes
from .power import _red_mask


def intact_number_views(rgb, crop):
    """Use source pixels, never the wall-erased intermediate, for the reread."""
    a,b,c,d=map(int,crop['glyph_bounds']);left,top,right,bottom=crop['bounds']
    # One column of whitespace must separate the glyph region from any wall.
    if any(a-1<=column<=c for column in crop['wall_columns']):return None
    if not (left<a<c<right and top<b<d<bottom):return None
    raw=rgb[b-1:d+1,a-1:c+1].copy();mask=_red_mask(raw)
    if (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()):return None
    mono=raw.copy();mono[:]=255;mono[mask]=0
    views=[cv2.resize(cv2.copyMakeBorder(v,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255)),
                      None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for v in (raw,mono)]
    return views,dict(glyph_bounds=[a,b,c,d],wall_columns=list(crop['wall_columns']),
                      source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                      unmodified_source_glyph=True)


def _confident(pair, threshold):
    return len(pair)==2 and all(isinstance(r,dict) and isinstance(r.get('text'),str)
        and type(r.get('score')) in (int,float) and math.isfinite(r['score'])
        and threshold<=r['score']<=1 for r in pair)


def _read(reader,jobs,batch_size):
    rows=[]
    for start in range(0,len(jobs),2*batch_size):
        chunk=jobs[start:start+2*batch_size];part=reader(chunk)
        if not isinstance(part,list) or len(part)!=len(chunk):
            raise ValueError('Observed pin review OCR result count mismatch')
        rows.extend(part)
    return rows


def review_observed_numbers(output,rgb,origin,reader,*,max_observations=512,batch_size=32,max_changes=64):
    for value,lower,upper in [(max_observations,1,1024),(batch_size,1,64),(max_changes,1,128)]:
        if type(value) is not int or not lower<=value<=upper:raise ValueError('Bounded integer review budgets required')
    report=dict(changes=[],rejected=[],deferred=[],eligible=0,number_views=0,name_views=0)
    if not callable(reader) or origin!=rgb.shape[0]:return output,report
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
           for cid,c in output['components'].items() if c['type']=='box'}
    cores=observed_red_cores(rgb,list(boxes.values()));red=_red_mask(rgb);observations=[];jobs=[]
    for cid,box in boxes.items():
        pins=output['pins'].get(cid,{})
        slots=lead_slots({'bbox':box},red,require_complete=True)
        owned=uniquely_owned_slots(slots,{k:[p['point']['x'],origin-p['point']['y']] for k,p in pins.items()})
        for key,slot in owned.items():
            name=pins[key].get('pinname','')
            if not name or name.upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:continue
            crop=separated_column_views(rgb,box,slot,list(owned.values()),cores=cores)
            intact=intact_number_views(rgb,crop) if crop is not None else None
            if intact is None:continue
            report['eligible']+=1
            if len(observations)>=max_observations:
                report['deferred'].append(dict(component=cid,pin=key,reason='observation_budget'));continue
            views,proof=intact
            observations.append(dict(component=cid,old=key.removeprefix('pin_'),pin_snapshot=copy.deepcopy(pins[key]),
                                     box=box,slot=slot,pitch=crop['pitch'],glyph_proof=proof))
            jobs.extend(views)
    proposals=[]
    try:
        readings=_read(reader,jobs,batch_size);report['number_views']=len(jobs)
        for i,row in enumerate(observations):
            pair=readings[2*i:2*i+2]
            if not _confident(pair,.99):continue
            target=agreed_number(pair)
            if target is None or target==row['old']:continue
            if 'pin_'+target in output['pins'][row['component']]:
                report['rejected'].append(dict(component=row['component'],old=row['old'],number=target,reason='occupied_target'));continue
            if len(proposals)>=max_changes:
                report['deferred'].append(dict(component=row['component'],old=row['old'],reason='change_budget'));continue
            proposals.append(dict(row,number=target,number_readings=pair))
        name_jobs=[];ready=[]
        for row in proposals:
            a,b,c,d=row['box'];x,y=row['slot']['point'];pitch=row['pitch']
            left,right=((math.ceil(a)+3,math.floor((a+c)/2)-3) if row['slot']['side']=='left'
                        else (math.ceil((a+c)/2)+3,math.floor(c)-3))
            top,bottom=math.floor(y-.45*pitch),math.ceil(y+.45*pitch)
            if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:
                report['rejected'].append(dict(component=row['component'],old=row['old'],reason='incomplete_name_view'));continue
            crop=rgb[top:bottom,left:right];mono=cv2.threshold(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            name_jobs.extend(cv2.resize(v,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
                             for v in (crop,cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB)))
            ready.append(dict(row,name_bounds=[left,top,right,bottom]))
        names=_read(reader,name_jobs,batch_size);report['name_views']=len(name_jobs)
        groups=defaultdict(list)
        for i,row in enumerate(ready):
            pair=names[2*i:2*i+2]
            if _confident(pair,.9) and all(r['text'].strip()==row['pin_snapshot']['pinname'] for r in pair):
                groups[row['component']].append(dict(row,name_readings=pair))
            else:report['rejected'].append(dict(component=row['component'],old=row['old'],reason='name_not_confirmed'))
    except (ValueError,TypeError,KeyError,RuntimeError) as error:
        report['rejected'].append(dict(reason='reader_failure',error_type=type(error).__name__))
        return output,report
    result=output
    for cid,group in groups.items():
        candidate,reason=apply_number_changes(result,group,allow_source_labels=True)
        if reason:report['rejected'].append(dict(component=cid,reason=reason))
        else:result=candidate;report['changes'].extend(group)
    return result,report
