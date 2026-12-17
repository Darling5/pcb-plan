"""Read-only reference/value/primitive ownership proposals without page templates.

This grammar covers horizontal capacitors below upright stacked text only.
It never edits detections, geometry, pins, nets, or submission output.
"""
from collections import Counter
from .segment import split_designator,classify_designator
from .capacitor_parameter_binding import bind_capacitor_parameters
import copy


def propose_capacitor_columns(texts,inventory):
    report=dict(proposals=[],rejected=[],inference_mutation_authorized=False)
    if len(texts)>4096 or len(inventory.get('primitives',[]))>128 or inventory.get('budget_exceeded'):
        report['rejected'].append(dict(reason='inventory_budget'));return report
    anchors=[]
    for index,t in enumerate(texts):
        ref,_=split_designator(t.get('text'));score=t.get('score',0)
        if classify_designator(ref)=='c' and type(score) in (int,float) and .9<=score<=1:
            anchors.append(dict(designator=ref,type='c',value=None,text_anchor=t,text_index=index))
    counts=Counter(a['designator'] for a in anchors)
    anchored,_=bind_capacitor_parameters(anchors,texts)
    candidates=[]
    for item in anchored:
        ref=item['designator'];field=item.get('capacitor_parameter_evidence')
        if counts[ref]!=1 or not field or field['kind']!='typed_capacitance_span':continue
        a,b,c,d=item['text_anchor']['bbox'];h=d-b
        x1,y1,x2,y2=field['bbox']
        if h<=0 or y2<=d:continue
        choices=[]
        for j,p in enumerate(inventory['primitives']):
            if p['orientation']!='h':continue
            pa,pb,pc,pd=p['plate_bbox'];cx=(pa+pc)/2
            if (abs(cx-(a+c)/2)>.75*h or abs(cx-(x1+x2)/2)>.75*h or
                    not 0<=pb-y2<=2*h):continue
            # Another printed reference in this column is a competing owner.
            if any(other['text_index']!=item['text_index'] and
                   abs((other['text_anchor']['bbox'][0]+other['text_anchor']['bbox'][2])/2-cx)<=.75*h and
                   b<=other['text_anchor']['bbox'][1]<=pd for other in anchors):continue
            choices.append(j)
        if len(choices)!=1:
            report['rejected'].append(dict(reference=ref,reason='nonunique_local_column',count=len(choices)));continue
        candidates.append(dict(reference=ref,text_index=item['text_index'],value=item['value'],
            model=choices[0],reference_bbox=[a,b,c,d],parameter_bbox=list(field['bbox'])))
    claims=Counter(p['model'] for p in candidates)
    for row in candidates:
        if claims[row['model']]==1:report['proposals'].append(row)
        else:report['rejected'].append(dict(reference=row['reference'],reason='competing_body_claims'))
    return report


def build_missing_column_capacitors(existing,texts,inventory,rgb):
    """Detached candidate records; never replace an existing identity or body.

    The normal inference/graph pipeline must separately validate this result
    before it can be committed. Existing records retain their exact values.
    """
    from .capacitor_primitive_inventory import build_capacitor_detections
    proposed=propose_capacitor_columns(texts,inventory)
    refs={d.get('designator') for d in existing};rows=[]
    report=dict(added=[],rejected=[],existing_records_changed=False,committed=False)
    def intersects(a,b):
        return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])
    for p in proposed['proposals']:
        ref=p['reference'];primitive=inventory['primitives'][p['model']]
        if ref in refs:
            report['rejected'].append(dict(reference=ref,reason='existing_reference'));continue
        if any(intersects(d.get('output_bbox') or d['bbox'],primitive['symbol_ink_bbox'])
               for d in existing if d.get('bbox')):
            report['rejected'].append(dict(reference=ref,reason='existing_body_owner'));continue
        anchor=texts[p['text_index']]
        if any(d.get('text_anchor') and intersects(d['text_anchor']['bbox'],anchor['bbox']) for d in existing):
            report['rejected'].append(dict(reference=ref,reason='existing_reference_span_owner'));continue
        rows.append(dict(reference=ref,text_index=p['text_index'],model=p['model'],
            raw_text=anchor['text'],text_bbox=list(anchor['bbox']),text_score=anchor['score'],
            body_bbox=primitive['plate_bbox'],contacts=primitive['contacts'],orientation=primitive['orientation']))
    built,_=build_capacitor_detections(inventory,dict(proposals=rows),texts,rgb)
    built,_=bind_capacitor_parameters(built,texts)
    accepted=[]
    for d in built:
        if d.get('value') is None:continue
        d['name']=d['designator']
        d['reference_evidence']='complete_primitive_unique_reference_capacitance_column'
        accepted.append(d);report['added'].append(d['designator'])
    return copy.deepcopy(existing)+accepted,report
