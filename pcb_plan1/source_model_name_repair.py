"""Repair non-model names on independently matched, existing box devices.

Never create a device or replace a plausible model/alias. Source captions are
read afresh; only a uniquely matched frame can replace a value/reference that
was mistakenly attached as the device name. Pin recovery follows downstream.
"""
import copy
from collections import Counter

from .model_caption_tokens import model_caption_candidate
from .source_frame_verification import observe_source_frames
from .source_frame_model_captions import observe_frame_model_captions
from .unique_body_assignment import forced_owners


def _same_frame(body, detection):
    a=body['bbox'];b=detection['bbox'];stroke=body['frame']['stroke_width']
    if max(abs(x-y) for x,y in zip(a,b))>max(3,3*stroke):return False
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return union>0 and intersection/union>=.8


def repair_source_model_names(detections,rgb,texts,reader):
    result=copy.deepcopy(detections)
    report=dict(updated=[],deferred=[],views=0,devices_added=0,pins_changed=0,
                plausible_existing_models_preserved=True)
    if not callable(reader):return result,report
    inventory=observe_source_frames(rgb)
    observed=observe_frame_model_captions(rgb,inventory,texts,reader)
    report['views']=observed['views'];report['source_caption_observations']=observed
    bodies={b['body_index']:b for b in observed['source_bodies']}
    captions=observed['ownership'];claims=Counter(d.get('designator') for d in detections)
    graph={}
    for i,o in enumerate(captions):
        graph[str(i)]=[str(j) for j,d in enumerate(detections) if d.get('type')=='box'
                       and claims[d.get('designator')]==1 and _same_frame(bodies[o['body_index']],d)]
    assignment=forced_owners(graph)
    for oi,di in assignment['forced'].items():
        o=captions[int(oi)];target=result[int(di)];old=target.get('name');literal=o['model_caption_literal']
        if isinstance(old,str) and old.strip()==literal:continue
        if model_caption_candidate(old)['eligible']:
            report['deferred'].append(dict(reference=target['designator'],reason='plausible_existing_model',
                                          existing=old,observed=literal));continue
        # A reference-shaped token may also be an actual manufacturer model
        # (for example a TP-prefixed IC). Lexical rejection is not enough to
        # disprove it. Repair only a literal value/power label, a missing name,
        # or the device's own printed reference used as its name.
        if (old is not None and str(old).strip() and str(old).strip()!=target['designator']
                and model_caption_candidate(old)['reason']!='value_or_power_label'):
            report['deferred'].append(dict(reference=target['designator'],reason='existing_name_not_disproven',
                                          existing=old,observed=literal));continue
        target['name']=literal
        report['updated'].append(dict(reference=target['designator'],before=old,after=literal,
            source_frame=bodies[o['body_index']]['bbox'],evidence=o['evidence']))
    return result,report
