"""Recover a perpendicular nominal capacitor axis from complete image primitives.

Only symmetric two-terminal capacitors are eligible. Identity, value and all
body/erasure boxes are preserved. The caller must re-extract and validate nets.
"""
import copy
import math
from collections import Counter
from .capacitor_primitive_inventory import observe_capacitor_inventory
from .segment import split_designator, synthesize_passive_pins


def recover_capacitor_axes(detections,rgb):
    inventory=observe_capacitor_inventory(rgb,complete_plate_gap_bounds=True)
    models=[p['image_model'] for p in inventory['primitives']]
    def covers(a,b):
        area=lambda v:max(0,v[2]-v[0])*max(0,v[3]-v[1])
        overlap=[max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
        return min(area(a),area(b))>0 and area(overlap)/min(area(a),area(b))>=.5
    options={i:[j for j,m in enumerate(models) if covers(d.get('output_bbox') or d['bbox'],m['body_bbox'])]
             for i,d in enumerate(detections) if d.get('type')=='c'}
    claims=Counter(j for choices in options.values() for j in choices)
    refs=Counter(d.get('designator') for d in detections)
    result=copy.deepcopy(detections);report=dict(updated=[],rejected=[],geometry_boxes_changed=False)
    for i,choices in options.items():
        item=detections[i];ref=item.get('designator');pins=item.get('pins',[])
        if len(choices)!=1 or claims[choices[0]]!=1 or refs[ref]!=1:continue
        model=models[choices[0]];axis=1 if model['orientation']=='v' else 0
        if len(pins)!=2 or {str(p.get('number')) for p in pins}!={'1','2'}:continue
        delta=[pins[0]['point'][k]-pins[1]['point'][k] for k in (0,1)]
        if abs(delta[axis])>=abs(delta[1-axis]) or abs(delta[1-axis])<4:continue
        anchor=item.get('text_anchor') or {};score=anchor.get('score',0)
        if (split_designator(anchor.get('text',''))[0]!=ref or
                not isinstance(score,(int,float)) or isinstance(score,bool) or
                not math.isfinite(score) or not .9<=score<=1):continue
        if any(str(p.get('name','')).strip() in ('+','-','A','K') for p in pins):continue
        box=model['body_bbox']
        if any(j!=i and other.get('type') not in ('c','gnd','v','net_input','net_output')
               and covers(other.get('output_bbox') or other['bbox'],box)
               for j,other in enumerate(detections)):
            report['rejected'].append(dict(reference=ref,reason='other_body_owner'));continue
        nominal=synthesize_passive_pins(model['center'],model['orientation'],'c',offset=1)
        ordered=sorted(model['contacts'],key=lambda p:p[axis],
                       reverse=nominal[0]['point'][axis]>nominal[1]['point'][axis])
        points={str(p['number']):list(q) for p,q in zip(nominal,ordered)}
        target=result[i]
        for pin in target['pins']:pin['point']=points[str(pin['number'])]
        target['orientation']=model['orientation'];target['visible_passive_pins']=True
        target['observed_passive_contacts']=copy.deepcopy(model)
        target.pop('measured_passive_evidence',None)
        report['updated'].append(dict(reference=ref,before=copy.deepcopy(pins),
            after=copy.deepcopy(target['pins']),evidence=copy.deepcopy(model)))
    return result,report


def refresh_axis_cut_points(detections,report,cut_points,pin_sources):
    """Refresh only repaired identities, preserving earlier cuts for all others."""
    changed={r['reference'] for r in report['updated']}
    points=list(cut_points)
    sources=copy.deepcopy(pin_sources)
    expected=sum(len(d.get('pins',[])) for d in detections)
    if len(points)!=expected or (sources is not None and len(sources)!=expected):
        raise ValueError('Passive axis repair requires aligned terminal snapshots')
    index=0
    for item in detections:
        for pin in item.get('pins',[]):
            if item['designator'] in changed:
                points[index]=tuple(pin['point'])
                if sources is not None:
                    if (sources[index]['component'],str(sources[index]['pin']))!=(item['designator'],str(pin['number'])):
                        raise ValueError('Terminal snapshot identity mismatch')
                    sources[index]['point']=list(pin['point'])
            index+=1
    return points,sources
