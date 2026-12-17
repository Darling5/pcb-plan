"""Read-only capacitor ownership proposals from a consistent page layout.

Inputs must be literal OCR and image-observed capacitor models. Proposals carry
no authority to edit detections, pins, nets or competition outputs.
"""
from collections import Counter
import math
import numpy as np
from .segment import classify_designator,split_designator,_gap


def propose_capacitor_layout(texts,models,*,minimum_seeds=6):
    if type(minimum_seeds) is not int or not 6<=minimum_seeds<=32:
        raise ValueError('At least six independent page layout seeds required')
    report=dict(proposals=[],rejected=[],templates={},network_mutation_authorized=False)
    if len(texts)>4096 or len(models)>128:
        report['rejected'].append(dict(reason='inventory_budget'));return report
    eligible=[]
    for index,model in enumerate(models):
        box=model.get('body_bbox');contacts=model.get('contacts',[])
        if (model.get('kind')!='observed_capacitor_contacts' or model.get('orientation') not in ('h','v')
                or not isinstance(box,(list,tuple)) or len(box)!=4
                or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box)
                or not box[0]<box[2] or not box[1]<box[3]
                or len(contacts)!=2):continue
        center=[(box[0]+box[2])/2,(box[1]+box[3])/2]
        eligible.append((index,model,center))
    rows=[]
    for index,text in enumerate(texts):
        key,_=split_designator(text.get('text'));box=text.get('bbox');score=text.get('score',0)
        if (classify_designator(key)!='c' or type(score) not in (int,float) or not .9<=score<=1
                or not isinstance(box,(list,tuple)) or len(box)!=4
                or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box)
                or not box[0]<box[2] or not box[1]<box[3]):continue
        height=box[3]-box[1];center=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
        for orientation in ('h','v'):
            cross=1 if orientation=='v' else 0
            choices=[]
            for model_index,model,body_center in eligible:
                if model['orientation']!=orientation:continue
                if abs(center[cross]-body_center[cross])>1.5*height or _gap(box,model['body_bbox'])>2*height:continue
                choices.append(dict(model=model_index,body_bbox=list(model['body_bbox']),
                    contacts=model['contacts'],offset=((center-body_center)/height).tolist()))
            if choices:rows.append(dict(reference=key,text_index=index,orientation=orientation,choices=choices))
    # A repeated literal at distinct spans cannot silently become one device.
    counts=Counter(row['reference'] for row in rows)
    rows=[r for r in rows if counts[r['reference']]==1]
    selected=[]
    for orientation in ('h','v'):
        group=[r for r in rows if r['orientation']==orientation]
        seeds=[r for r in group if len(r['choices'])==1]
        seed_claims=Counter(r['choices'][0]['model'] for r in seeds)
        seeds=[r for r in seeds if seed_claims[r['choices'][0]['model']]==1]
        if len(seeds)<minimum_seeds:
            report['rejected'].append(dict(orientation=orientation,reason='insufficient_page_seeds',count=len(seeds)))
            continue
        offsets=np.array([r['choices'][0]['offset'] for r in seeds]);median=np.median(offsets,axis=0)
        mad=np.median(np.abs(offsets-median),axis=0)
        if np.max(mad)>.25 or np.max(np.linalg.norm(offsets-median,axis=1))>.5:
            report['rejected'].append(dict(orientation=orientation,reason='inconsistent_page_layout'));continue
        report['templates'][orientation]=dict(seed_count=len(seeds),median=median.tolist(),mad=mad.tolist(),
                                               seed_references=[r['reference'] for r in seeds])
        for row in group:
            ranked=sorted((float(np.linalg.norm(np.array(c['offset'])-median)),c['model'],c) for c in row['choices'])
            if ranked[0][0]>.5 or len(ranked)>1 and ranked[1][0]-ranked[0][0]<.5:
                report['rejected'].append(dict(reference=row['reference'],reason='weak_or_tied_layout_match'));continue
            winner=ranked[0][2]
            selected.append(dict(reference=row['reference'],text_index=row['text_index'],orientation=orientation,
                text_bbox=list(texts[row['text_index']]['bbox']),raw_text=texts[row['text_index']]['text'],
                text_score=texts[row['text_index']]['score'],
                model=winner['model'],body_bbox=winner['body_bbox'],contacts=winner['contacts'],
                layout_distance=ranked[0][0],candidate_count=len(ranked)))
    claims=Counter(row['model'] for row in selected)
    for row in selected:
        if claims[row['model']]!=1:
            report['rejected'].append(dict(reference=row['reference'],reason='competing_reference_claims'))
        else:report['proposals'].append(row)
    return report


def reassign_closed_layout_cycles(detections,proposal):
    """Exchange reference fields only in fully observed, exclusive cycles.

    Body records, their order, geometry and pin arrays stay in place. Missing
    identities and open chains remain unresolved instead of displacing records.
    """
    import copy
    original=copy.deepcopy(detections);result=copy.deepcopy(detections)
    report=dict(cycles=[],rejected=[],unchanged=[],body_inventory_preserved=True)
    counts=Counter(d.get('designator') for d in detections)
    index={d['designator']:i for i,d in enumerate(detections) if counts[d.get('designator')]==1}
    def covers(a,b):
        area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
        intersection=[max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
        return min(area(a),area(b))>0 and area(intersection)/min(area(a),area(b))>=.5
    mapping={};targets={}
    proposal_counts=Counter(p['reference'] for p in proposal['proposals'])
    all_body_claims=Counter()
    for row in proposal['proposals']:
        owners=[i for i,d in enumerate(original) if d.get('bbox') and
                covers(d.get('output_bbox') or d['bbox'],row['body_bbox'])]
        if len(owners)==1:all_body_claims[owners[0]]+=1
    for row in proposal['proposals']:
        ref=row['reference'];source=index.get(ref)
        if source is None or proposal_counts[ref]!=1:
            report['rejected'].append(dict(reference=ref,reason='missing_or_duplicate_existing_reference'));continue
        device=original[source];anchor=device.get('text_anchor') or {}
        if device.get('type')!='c' or split_designator(anchor.get('text'))[0]!=ref:
            report['rejected'].append(dict(reference=ref,reason='literal_reference_not_bound'));continue
        owners=[i for i,d in enumerate(original) if d.get('bbox') and
                covers(d.get('output_bbox') or d['bbox'],row['body_bbox'])]
        if len(owners)!=1:
            report['rejected'].append(dict(reference=ref,
                reason='missing_existing_body' if not owners else 'nonexclusive_existing_body'));continue
        target=owners[0];owner=original[target]
        if all_body_claims[target]!=1:
            report['rejected'].append(dict(reference=ref,reason='competing_layout_body_proposals'));continue
        if (owner.get('type')!='c' or counts[owner['designator']]!=1
                or owner.get('orientation')!=row['orientation'] or device.get('orientation')!=row['orientation']
                or any({str(p['number']) for p in d.get('pins',[])}!={'1','2'}
                       or len(d.get('pins',[]))!=2 for d in (device,owner))):
            report['rejected'].append(dict(reference=ref,reason='body_or_pin_identity_conflict'));continue
        mapping[ref]=owner['designator'];targets[ref]=target
    claims=Counter(targets.values())
    for ref in list(mapping):
        if claims[targets[ref]]!=1:
            report['rejected'].append(dict(reference=ref,reason='competing_existing_body_claims'))
            del mapping[ref];del targets[ref]
    visited=set()
    for start in sorted(mapping):
        if start in visited:continue
        path=[];current=start
        while current in mapping and current not in path and current not in visited:
            path.append(current);current=mapping[current]
        visited.update(path)
        if current!=start:
            report['rejected'].append(dict(references=path,reason='open_or_unresolved_identity_chain'));continue
        if len(path)==1:
            report['unchanged'].append(start);continue
        for ref in path:
            source=original[index[ref]];target=result[targets[ref]]
            for field in ('designator','text_anchor','name','value','score'):
                target[field]=copy.deepcopy(source.get(field))
            target['reference_evidence']='closed_page_layout_cycle'
        report['cycles'].append(path)
    return result,report


def recover_capacitor_layout_identities(detections,texts,rgb):
    """Observe complete colored plates; return only closed identity exchanges."""
    from .observed_passive_contacts import observe_capacitor_contacts
    pixels=rgb.astype(np.int16);models=[]
    for channel in range(3):
        others=[i for i in range(3) if i!=channel]
        mask=(pixels[:,:,channel]>np.max(pixels[:,:,others],axis=2)+25)&(pixels[:,:,channel]>90)
        models.extend(observe_capacitor_contacts(rgb,mask,allow_inward_axial_pixel=True))
        if len(models)>128:
            import copy
            return copy.deepcopy(detections),dict(cycles=[],rejected=[dict(reason='model_budget')],proposal=None)
    proposed=propose_capacitor_layout(texts,models)
    result,report=reassign_closed_layout_cycles(detections,proposed)
    report['proposal']=proposed
    return result,report
