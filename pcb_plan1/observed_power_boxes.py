"""Correct a disjoint power estimate using joint existing-pin/body/text proof."""
import copy
import math
from collections import Counter

from .node_attached_power import inspect
from .power import fit_voltage_symbol_body
from .power_label_review import label_views
from .voltage_recovery import _transform_bounds, _overlaps


def review_observed_power_boxes(output,rgb,origin,reader,*,texts=None,junctions=None,max_changes=4):
    result=copy.deepcopy(output)
    report={'changes':[],'rejected':[],'views':0}
    if not isinstance(max_changes,int) or isinstance(max_changes,bool) or not 0<=max_changes<=4:
        raise ValueError('Power box budget must be an integer in [0,4]')
    if texts is None or junctions is None or not callable(reader) or max_changes==0 or origin!=rgb.shape[0]:
        return result,report
    inventory=inspect(rgb,junctions,output)
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for cid,c in output['components'].items()}
    blocked=[b for cid,b in boxes.items() if output['components'][cid]['type'] not in {'v','gnd'}]
    plans=[];views=[];h,w=rgb.shape[:2]
    for cid,c in output['components'].items():
        if c['type']!='v' or set(output['pins'].get(cid,{}))!={'pin_1'}:continue
        pin=output['pins'][cid]['pin_1']['point'];point=[pin['x'],origin-pin['y']];old=boxes[cid]
        anchors=[]
        for t in texts:
            score=t.get('score');b=t.get('bbox')
            if (t.get('text')==c.get('value') and isinstance(score,(int,float)) and not isinstance(score,bool)
                    and math.isfinite(score) and .9<=score<=1 and isinstance(b,(list,tuple)) and len(b)==4
                    and b[0]<b[2] and b[1]<b[3] and b[0]<=(old[0]+old[2])/2<=b[2]
                    and b[1]<=(old[1]+old[3])/2<=b[3]):anchors.append(t)
        if len(anchors)!=1:continue
        anchor=anchors[0];choices=[]
        for body in inventory['new_body_candidates']:
            a,b,cx,d=body['bbox']
            if _overlaps(old,body['bbox']) or not a-2<=point[0]<=cx+2 or not b-2<=point[1]<=d+2:continue
            if any(_overlaps(body['bbox'],box) for box in blocked):continue
            if fit_voltage_symbol_body(rgb,body['bbox'],blocked_boxes=blocked,candidates=inventory['all_body_candidates']) is None:continue
            left,top,right,bottom=_transform_bounds(body['bbox'],w,h,body['rotation'])
            ta,tb,tc,td=_transform_bounds(anchor['bbox'],w,h,body['rotation'])
            span=max(right-left,bottom-top)
            if not (-1<=top-td<=span and left-span<=(ta+tc)/2<=right+span):continue
            choices.append(body)
        if len(choices)!=1:continue
        crops=label_views(rgb,anchor['bbox'])
        if len(crops)!=2:continue
        plans.append(dict(component=cid,before=list(c['bbox']),body=choices[0],label=c['value'],anchor=anchor))
        views.extend(crops)
    if len(plans)>max_changes:
        report['rejected'].append({'reason':'power_box_budget_exceeded'});return result,report
    if not plans:return result,report
    report['views']=len(views)
    try:
        readings=reader(views)
        if not isinstance(readings,list) or len(readings)!=len(views):raise ValueError('Power box recognition length mismatch')
        counts=Counter(tuple(p['body']['bbox']) for p in plans)
        for i,p in enumerate(plans):
            pair=readings[2*i:2*i+2]
            if (counts[tuple(p['body']['bbox'])]!=1 or not all(isinstance(r,dict) and r.get('text')==p['label']
                    and isinstance(r.get('score'),(int,float)) and not isinstance(r['score'],bool)
                    and math.isfinite(r['score']) and .9<=r['score']<=1 for r in pair)):
                report['rejected'].append({**p,'reason':'body_or_label_not_unique','readings':pair});continue
            a,b,c,d=p['body']['bbox'];after=[a,origin-d,c,origin-b]
            result['components'][p['component']]['bbox']=after
            report['changes'].append({**p,'after':after,'readings':pair})
    except Exception as error:
        return copy.deepcopy(output),{'changes':[],'rejected':[{'reason':'reader_failed','detail':str(error)}],'views':len(views)}
    return result,report
