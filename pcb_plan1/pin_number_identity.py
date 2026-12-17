"""Joint number/name observations and atomic identity-only reference updates."""
import copy
import math
import re
from collections import Counter

import cv2

from .edarace_bridge import parse_hypergraph, split_ref
from .green_wire_layer import observed_red_cores
from .partial_pin_review import lead_slots
from .pin_bank_numbers import agreed_number
from .pin_number_column import separated_column_views, uniquely_owned_slots
from .power import _red_mask


def apply_number_changes(output, proposals, *, allow_source_labels=False,allow_target_labels=False):
    """All-or-none update; preserve physical nodes, edges and net ownership."""
    result = copy.deepcopy(output)
    if type(allow_source_labels) is not bool:
        raise ValueError('Source-label transaction mode must be boolean')
    if type(allow_target_labels) is not bool:
        raise ValueError('Target-label transaction mode must be boolean')
    if not proposals:
        return result, None
    sources = [(p['component'],p['old']) for p in proposals]
    targets = [(p['component'],p['number']) for p in proposals]
    if len(set(sources)) != len(sources) or len(set(targets)) != len(targets):
        return result, 'competing_batch_identities'
    members = {nid:parse_hypergraph(n['hyperGraph'],output['components']) for nid,n in output['nets'].items()}
    counts = Counter(split_ref(ref,output['components']) for refs in members.values() for ref in refs)
    for p in proposals:
        cid,old,new=p['component'],p['old'],p['number']
        valid_old = isinstance(old,str) and (old.isdigit() or
                    allow_source_labels and re.fullmatch(r'[A-Za-z0-9]+',old))
        valid_new=isinstance(new,str) and (re.fullmatch(r'[0-9]{1,3}',new) or
                  allow_target_labels and re.fullmatch(r'[A-Za-z]{1,2}[0-9]{1,3}',new))
        if not valid_old or not valid_new:
            return result, 'invalid_numeric_identity'
        group=output['pins'].get(cid,{})
        if ('pin_'+old not in group or 'pin_'+new in group or old==new or
                counts[(cid,old)]!=1 or counts[(cid,new)]!=0):
            return result, 'missing_duplicate_or_occupied_identity'
        if group['pin_'+old] != p['pin_snapshot']:
            return result, 'stale_pin_snapshot'
    mapping={source:target for source,target in zip(sources,targets)}
    for p in proposals:
        group=result['pins'][p['component']]
        group['pin_'+p['number']]=group.pop('pin_'+p['old'])
    for nid,refs in members.items():
        replaced=[]
        changed=False
        for ref in refs:
            key=split_ref(ref,output['components'])
            if key in mapping:
                cid,number=mapping[key]
                replaced.append(cid+'.'+number)
                changed=True
            else:
                replaced.append(ref)
        if changed:
            result['nets'][nid]['hyperGraph']='('+','.join(replaced)+')'
    return result, None


def review_pin_number_identities(output,rgb,origin,reader,*,max_changes=4):
    report={'changes':[],'rejected':[],'number_views':0,'name_views':0}
    if not isinstance(max_changes,int) or isinstance(max_changes,bool) or not 0<=max_changes<=4:
        raise ValueError('Identity update budget must be an integer in [0,4]')
    if not callable(reader) or origin!=rgb.shape[0] or max_changes==0:
        return copy.deepcopy(output),report
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
           for cid,c in output['components'].items() if c['type']=='box'}
    cores=observed_red_cores(rgb,list(boxes.values()))
    red=_red_mask(rgb)
    observations=[]
    for cid,box in boxes.items():
        slots=lead_slots({'bbox':box},red,require_complete=True)
        pins=output['pins'].get(cid,{})
        points={k:[p['point']['x'],origin-p['point']['y']] for k,p in pins.items()}
        owned=uniquely_owned_slots(slots,points)
        for key,slot in owned.items():
            name=str(pins[key].get('pinname',''))
            if not name or name.upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:
                continue
            crop=separated_column_views(rgb,box,slot,list(owned.values()),cores=cores)
            if crop is not None:
                observations.append(dict(component=cid,old=key.removeprefix('pin_'),pin_snapshot=copy.deepcopy(pins[key]),
                                         slot=slot,crop=crop,box=box))
    if len(observations)>160:
        report['rejected'].append({'reason':'number_view_budget_exceeded'})
        return copy.deepcopy(output),report
    if not observations:
        return copy.deepcopy(output),report
    report['number_views']=2*len(observations)
    proposals=[]
    try:
        readings=reader([v for p in observations for v in p['crop']['views']])
        if not isinstance(readings,list) or len(readings)!=report['number_views']:
            raise ValueError('Number observation length mismatch')
        for i,p in enumerate(observations):
            pair=readings[2*i:2*i+2]
            if not all(isinstance(r,dict) and isinstance(r.get('text'),str) and
                       isinstance(r.get('score'),(int,float)) and not isinstance(r['score'],bool) and
                       math.isfinite(r['score']) and .99<=r['score']<=1 for r in pair):
                continue
            target=agreed_number(pair)
            if target is None or target==p['old'] or any(r['score']<.99 for r in pair):
                continue
            if not p['old'].isdigit() or 'pin_'+target in output['pins'][p['component']]:
                report['rejected'].append({'component':p['component'],'old':p['old'],'number':target,'reason':'occupied_or_non_numeric'})
                continue
            proposals.append({**{k:v for k,v in p.items() if k!='crop'},'number':target,'number_readings':pair,
                              'glyph_bounds':p['crop']['glyph_bounds'],'pitch':p['crop']['pitch']})
        if len(proposals)>max_changes:
            report['rejected'].append({'reason':'identity_change_budget_exceeded'})
            return copy.deepcopy(output),report
        if not proposals:
            return copy.deepcopy(output),report
        views=[]
        for p in proposals:
            a,b,c,d=p['box'];x,y=p['slot']['point'];pitch=p['pitch']
            left,right=(math.ceil(a)+3,math.floor((a+c)/2)-3) if p['slot']['side']=='left' else (math.ceil((a+c)/2)+3,math.floor(c)-3)
            top,bottom=math.floor(y-.45*pitch),math.ceil(y+.45*pitch)
            if not 0<=left<right<=rgb.shape[1] or not 0<=top<bottom<=rgb.shape[0]:
                raise ValueError('Incomplete name observation')
            crop=rgb[top:bottom,left:right]
            mono=cv2.threshold(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
            views.extend(cv2.resize(v,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
                         for v in (crop,cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB)))
            p['name_bounds']=[left,top,right,bottom]
        report['name_views']=len(views)
        readings=reader(views)
        if not isinstance(readings,list) or len(readings)!=len(views):
            raise ValueError('Name observation length mismatch')
        accepted=[]
        for i,p in enumerate(proposals):
            pair=readings[2*i:2*i+2]
            valid=all(isinstance(r,dict) and str(r.get('text','')).strip()==p['pin_snapshot']['pinname'] and
                      isinstance(r.get('score'),(int,float)) and not isinstance(r['score'],bool) and
                      math.isfinite(r['score']) and .9<=r['score']<=1 for r in pair)
            if valid:
                accepted.append({**p,'name_readings':pair})
            else:
                report['rejected'].append({'component':p['component'],'old':p['old'],'reason':'name_not_confirmed','readings':pair})
    except Exception as error:
        report['rejected'].append({'reason':'reader_or_observation_failed','detail':str(error)})
        return copy.deepcopy(output),report
    result,reason=apply_number_changes(output,accepted)
    if reason is not None:
        report['rejected'].append({'reason':reason})
    else:
        report['changes']=accepted
    return result,report
