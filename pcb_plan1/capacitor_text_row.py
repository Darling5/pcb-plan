"""Read-only ownership for a complete capacitor between two staggered fields.

The reference occupies the upper left and literal capacitance the lower right.
These proposals never authorize replacing a detection or editing a network.
"""
from collections import Counter

from .segment import split_designator, classify_designator
from .capacitor_parameter_binding import is_capacitance_literal


def propose_capacitor_rows(texts,inventory):
    report=dict(proposals=[],rejected=[],inference_mutation_authorized=False,
                network_mutation_authorized=False)
    models=inventory.get('primitives',[])
    if len(texts)>4096 or len(models)>128 or inventory.get('budget_exceeded'):
        report['rejected'].append(dict(reason='inventory_budget'));return report
    confident=[(i,t) for i,t in enumerate(texts)
               if type(t.get('score')) in (int,float) and .9<=t['score']<=1]
    refs=[(i,t,split_designator(t.get('text'))[0]) for i,t in confident
          if classify_designator(split_designator(t.get('text'))[0])=='c']
    counts=Counter(ref for _,_,ref in refs)
    values=[(i,t) for i,t in confident if is_capacitance_literal(t.get('text'))]
    candidates=[]
    for index,model in enumerate(models):
        evidence=model.get('image_model',{})
        stems=evidence.get('stem_evidence',[])
        if (model.get('orientation')!='h' or evidence.get('kind')!='observed_capacitor_contacts'
                or len(stems)!=2 or stems[0].get('label')==stems[1].get('label')):continue
        a,b,c,d=model['plate_bbox'];height=d-b;cy=(b+d)/2
        if height<=0:continue
        owners=[];parameters=[]
        for i,t,ref in refs:
            x1,y1,x2,y2=t['bbox'];text_height=y2-y1
            if (counts[ref]==1 and text_height>0 and b<=(y1+y2)/2<=cy
                    and 0<=a-x2<=max(height,text_height)):owners.append((i,t,ref))
        for i,t in values:
            x1,y1,x2,y2=t['bbox']
            if y2>y1 and x1>=a and cy<=(y1+y2)/2<=d and 0<=(x1+x2)/2-c<=height:
                parameters.append((i,t))
        if len(owners)!=1 or len(parameters)!=1:continue
        i,t,ref=owners[0];j,value=parameters[0]
        candidates.append(dict(reference=ref,text_index=i,value_text_index=j,
            value=value['text'].strip(),model=index,reference_bbox=list(t['bbox']),
            parameter_bbox=list(value['bbox'])))
    ref_claims=Counter(p['text_index'] for p in candidates)
    value_claims=Counter(p['value_text_index'] for p in candidates)
    for p in candidates:
        if ref_claims[p['text_index']]==value_claims[p['value_text_index']]==1:
            report['proposals'].append(p)
        else:report['rejected'].append(dict(reference=p['reference'],reason='shared_text_owner'))
    return report
