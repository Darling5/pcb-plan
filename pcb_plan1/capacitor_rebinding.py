"""Replace a disproven plate-pair binding using exclusive image/text ownership."""
import copy
import math
from collections import Counter

import cv2

from .capacitor_geometry import find_capacitor_plates
from .capacitor_primitive_inventory import observe_capacitor_inventory,build_capacitor_detections
from .capacitor_text_row import propose_capacitor_rows
from .power import _red_mask
from .segment import capacitor_plate_pin_offset


def supported_contacts(item,primitive):
    pins=item.get('pins',[]);contacts=primitive['contacts']
    choices=[[i for i,p in enumerate(contacts) if math.dist(pin['point'],p)<=3] for pin in pins]
    return len(pins)==2 and all(len(v)==1 for v in choices) and len({v[0] for v in choices})==2


def connected_legacy_pair(item,plates,labels):
    pins=item.get('pins',[])
    if len(pins)!=2:return False
    span=math.dist(pins[0]['point'],pins[1]['point'])
    for plate in plates:
        if (plate['orientation']!=item.get('orientation') or
                math.dist(plate['centre'],item['centre'])>1 or
                abs(span-2*capacitor_plate_pin_offset(plate))>2):continue
        a,b,c,d=plate['bbox'];cx,cy=plate['centre']
        samples=([cx,b],[cx,d]) if plate['orientation']=='v' else ([a,cy],[c,cy])
        owners=[]
        for x,y in samples:
            x,y=round(x),round(y)
            ids=set(labels[max(0,y-1):y+2,max(0,x-1):x+2].ravel())-{0}
            owners.append(ids)
        if len(owners[0])==len(owners[1])==1 and owners[0]==owners[1]:return True
    return False


def rebind_disproven_capacitors(detections,texts,rgb):
    result=copy.deepcopy(detections);report=dict(updated=[],rejected=[],network_changed=False)
    inventory=observe_capacitor_inventory(rgb,complete_plate_gap_bounds=True)
    if inventory['budget_exceeded']:return result,report
    proposals=propose_capacitor_rows(texts,inventory)['proposals']
    models=inventory['primitives'];counts=Counter(d.get('designator') for d in detections)
    byref={d['designator']:i for i,d in enumerate(detections) if counts[d['designator']]==1}
    rows={p['reference']:p for p in proposals}
    plates=find_capacitor_plates(rgb)
    _,labels=cv2.connectedComponents(_red_mask(rgb).astype('uint8'),connectivity=8)
    def intersects(a,b):return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])
    for p in proposals:
        ref=p['reference']
        if ref not in byref:continue
        index=byref[ref];old=detections[index];primitive=models[p['model']]
        if old.get('type')!='c' or {str(v.get('number')) for v in old.get('pins',[])}!={'1','2'}:continue
        if any(str(v.get('name','')).strip() in {'+','-','A','K'} for v in old['pins']):continue
        if any(supported_contacts(old,m) for m in models):continue
        if not connected_legacy_pair(old,plates,labels):continue
        if old.get('value') not in (None,p['value']):
            report['rejected'].append(dict(reference=ref,reason='conflicting_literal_value'));continue
        conflict=False
        for j,other in enumerate(detections):
            if j==index or not intersects(other.get('output_bbox') or other['bbox'],primitive['plate_bbox']):continue
            own=rows.get(other.get('designator'))
            # A measured sibling owns its own disjoint primitive; its synthetic
            # display box must not steal a neighboring capacitor's plate pixels.
            if (own and other.get('type')=='c' and supported_contacts(other,models[own['model']])
                    and not intersects(models[own['model']]['symbol_ink_bbox'],primitive['symbol_ink_bbox'])):continue
            conflict=True;break
        if conflict:
            report['rejected'].append(dict(reference=ref,reason='competing_body_owner'));continue
        anchor=texts[p['text_index']]
        layout=dict(proposals=[dict(reference=ref,model=p['model'],text_index=p['text_index'],
            raw_text=anchor['text'],text_bbox=anchor['bbox'],text_score=anchor['score'],
            body_bbox=primitive['plate_bbox'],contacts=primitive['contacts'],orientation=primitive['orientation'])])
        built,_=build_capacitor_detections(inventory,layout,texts,rgb)
        if len(built)!=1:continue
        target=result[index]
        for key in ('bbox','output_bbox','wire_bbox','centre','orientation','pins','visible_passive_pins',
                    'observed_passive_contacts','primitive_evidence'):
            target[key]=copy.deepcopy(built[0][key])
        target.pop('measured_passive_evidence',None)
        target['value']=p['value']
        target['capacitor_parameter_evidence']=dict(kind='typed_capacitance_span',literal=p['value'],
            bbox=p['parameter_bbox'],layout='upper_left_reference_lower_right_value')
        target['reference_evidence']='exclusive_complete_primitive_and_staggered_literal_fields'
        report['updated'].append(dict(reference=ref,before=copy.deepcopy(old['pins']),
            after=copy.deepcopy(target['pins']),primitive_id=primitive['primitive_id']))
    return result,report
