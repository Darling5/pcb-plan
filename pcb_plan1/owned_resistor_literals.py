"""Bind exact numeric OCR literals only to current, complete resistor geometry.

No value interpretation, unit conversion, or OCR correction occurs here.
"""
import copy
import math
from collections import Counter
from .small_reference_words import measured_reference_bounds,NUMERIC_LITERAL


def _box(value):
    return (isinstance(value,(list,tuple)) and len(value)==4 and
            all(type(v) in (int,float) and math.isfinite(v) for v in value) and
            value[2]>value[0] and value[3]>value[1])


def _overlap(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def _gap(a,b):
    return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))


def reading_box(box,angle,size):
    x,y,z,w=box;width,height=size
    if angle==0:return list(box)
    if angle==90:return [y,width-z,w,width-x]
    if angle==270:return [height-w,x,height-y,z]
    raise ValueError('Unsupported literal reading orientation')


def bind_owned_resistor_literals(detections,literals,image_size):
    report={'updates':[],'rejected':[],'geometry_or_network_changes':False}
    if len(literals)>512:return dict(report,reason='literal_budget')
    width,height=image_size
    if any(type(v) is not int or v<=0 for v in image_size):raise ValueError('Positive image size required')
    valid={}
    for literal in literals:
        text=literal.get('text');reads=literal.get('readings');box=literal.get('bbox');angle=literal.get('orientation')
        if (not isinstance(text,str) or not NUMERIC_LITERAL.fullmatch(text) or not _box(box)
                or not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height)
                or type(angle) is not int or angle not in (0,90,270)
                or type(literal.get('colour_band')) is not int or not 0<=literal['colour_band']<6
                or not isinstance(reads,list) or len(reads)!=2 or any(
                    not isinstance(r,dict) or r.get('text')!=text or type(r.get('score')) not in (int,float)
                    or not math.isfinite(r['score']) or not .95<=r['score']<=1 for r in reads)):continue
        valid[(text,tuple(box),angle,literal['colour_band'])]=literal
    counts=Counter(d.get('designator') for d in detections);plans=[]
    for item in detections:
        cid=item.get('designator');e=item.get('small_owned_resistor_evidence',{});pins=item.get('pins',[])
        if (item.get('type')!='r' or item.get('value') not in (None,'') or counts[cid]!=1
                or item.get('visible_passive_pins') is not True or not isinstance(e,dict)
                or e.get('kind')!='rectangular_resistor_contacts' or not _box(item.get('bbox'))
                or e.get('body_bbox')!=item['bbox'] or len(pins)!=2 or len(e.get('contacts',[]))!=2):continue
        if len({str(p['number']) for p in pins})!=2:continue
        if sorted(tuple(p['point']) for p in pins)!=sorted(tuple(p['point']) for p in e['contacts']):continue
        anchor=item.get('text_anchor');word=measured_reference_bounds(anchor,cid)
        if not _box(word):continue
        metadata=anchor.get('measured_reference_confirmation') or anchor
        band=metadata.get('colour_band');angle=metadata.get('reference_orientation',0)
        if type(band) is not int or not 0<=band<6 or type(angle) is not int or angle not in (0,90,270):continue
        ref=reading_box(word,angle,image_size);body=reading_box(item['bbox'],angle,image_size)
        font=ref[3]-ref[1];limit=min(45,3*font);choices=[]
        if _gap(ref,body)>limit:continue
        for key,literal in valid.items():
            if literal['colour_band']!=band or literal['orientation']!=angle:continue
            value=reading_box(literal['bbox'],angle,image_size);fh=value[3]-value[1]
            if not .65<=fh/font<=1.5 or abs(value[0]-ref[0])>.5*max(fh,font):continue
            if not ((ref[2]<=body[0] and value[2]<=body[0]) or
                    (ref[0]>=body[2] and value[0]>=body[2])):continue
            row_gap=max(ref[1]-value[3],value[1]-ref[3])
            if not 0<=row_gap<=max(fh,font) or _gap(value,body)>limit:continue
            foreign=False
            for other in detections:
                if other is item:continue
                ob=other.get('bbox');ow=measured_reference_bounds(other.get('text_anchor'),other.get('designator'))
                if any(_box(b) and _overlap(literal['bbox'],b) for b in (ob,ow)):
                    foreign=True;break
            if not foreign:choices.append(key)
        if len(choices)==1:plans.append((item,choices[0]))
        elif choices:report['rejected'].append(dict(component=cid,reason='multiple_adjacent_literals'))
    claims=Counter(key for _,key in plans)
    for item,key in plans:
        if claims[key]!=1:
            report['rejected'].append(dict(component=item['designator'],reason='competing_literal_owner'));continue
        literal=valid[key];before=item.get('value');item['value']=literal['text']
        report['updates'].append(dict(component=item['designator'],before=before,value=literal['text'],
            evidence=copy.deepcopy(literal),source='exact_numeric_row_beside_measured_resistor'))
    return report
