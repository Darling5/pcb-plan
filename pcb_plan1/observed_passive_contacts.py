"""Observe passive contacts from complete raw plate/bar and stem profiles.

No identifier, catalogue, expected coordinates or nominal lead length supplies
a terminal. These models carry no authority to edit a component or a net.
"""
import math
import copy
from collections import Counter

import cv2
import numpy as np

from .capacitor_geometry import find_capacitor_plates
from .ground_geometry import _horizontal_ground_candidates
from .segment import ink_mask


def _binary(rgb, mask):
    mask=np.asarray(mask)
    if mask.shape!=rgb.shape[:2] or not np.isin(mask,(0,1)).all():
        raise ValueError('Same-size binary component ink required')
    return mask.astype(bool)


def _stem(labels, stats, label, vertical, boundary, direction, span, *, allow_inward_axial_pixel=False,
          include_bar_extent=False):
    x,y,w,h,_=map(int,stats[label]);component=labels[y:y+h,x:x+w]==label
    view=component if vertical else component.T
    along,cross=(y,x) if vertical else (x,y)
    width=view.shape[1]
    if not .75*span<=width<=1.4*span:return None
    profile=view.sum(1);bars=np.flatnonzero(profile>=.75*width)
    if (not len(bars) or bars[-1]-bars[0]+1!=len(bars) or len(bars)>5 or
            abs(along+float(np.median(bars))-boundary)>3):return None
    inner=view[bars[-1]+1:] if direction<0 else view[:bars[0]]
    stem=view[:bars[0]] if direction<0 else view[bars[-1]+1:]
    if len(stem)<2 or not ((stem.sum(1)>=1)&(stem.sum(1)<=5)).all():return None
    centers=[float(np.flatnonzero(row).mean()) for row in stem]
    middle=float(np.median(centers))
    if max(abs(v-middle) for v in centers)>1.5:return None
    if inner.any():
        # A single observed axis pixel can extend past a rasterized plate.
        # It is not a license to erase a gap-facing branch or continuous wire.
        if not (allow_inward_axial_pixel and len(inner)==1 and inner.sum()==1 and
                abs(float(np.flatnonzero(inner[0])[0])-middle)<=.5):return None
    extreme=along if direction<0 else along+len(view)-1
    point=[cross+middle,extreme] if vertical else [extreme,cross+middle]
    bar=[cross+middle,along+float(np.median(bars))] if vertical else [along+float(np.median(bars)),cross+middle]
    result=dict(point=point,bar_point=bar,label=int(label),component_bbox=[x,y,x+w-1,y+h-1])
    if include_bar_extent:result['bar_axis_extent']=[along+int(bars[0]),along+int(bars[-1])]
    return result


def _outside_contact(rgb, mask, ink, point, vertical, direction):
    x,y=map(round,point);dx,dy=(0,direction) if vertical else (direction,0)
    # Require the next actual pixel section, never a search over a white gap.
    qx,qy=x+dx,y+dy
    if not 1<=qx<rgb.shape[1]-1 or not 1<=qy<rgb.shape[0]-1:return False
    section=(slice(qy-1,qy+2),qx) if not vertical else (qy,slice(qx-1,qx+2))
    return bool((ink[section]&~mask[section]).any())


def observe_capacitor_contacts(rgb, observed_plate_mask, *, allow_inward_axial_pixel=False,
                               complete_plate_gap_bounds=False):
    if type(complete_plate_gap_bounds) is not bool:
        raise ValueError('Complete plate gap bounds require a boolean')
    if type(allow_inward_axial_pixel) is not bool:
        raise ValueError('Inward axial pixel observation requires a boolean')
    mask=_binary(rgb,observed_plate_mask);ink=ink_mask(rgb).astype(bool)
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    models=[]
    for plate in find_capacitor_plates(rgb,observed_plate_mask=mask):
        a,b,c,d=plate['bbox'];vertical=plate['orientation']=='v';span=c-a if vertical else d-b
        contacts=[]
        for boundary,direction in zip((b,d) if vertical else (a,c),(-1,1)):
            center=list(plate['centre']);center[1 if vertical else 0]=boundary;x,y=map(round,center)
            nearby=set(np.unique(labels[max(0,y-1):y+2,max(0,x-1):x+2]))-{0}
            choices=[s for label in nearby for s in [_stem(labels,stats,label,vertical,boundary,direction,span,
                       allow_inward_axial_pixel=allow_inward_axial_pixel,
                       include_bar_extent=complete_plate_gap_bounds)]
                     if s is not None and _outside_contact(rgb,mask,ink,s['point'],vertical,direction)]
            if len(choices)!=1:break
            contacts.append(choices[0])
        if len(contacts)!=2 or contacts[0]['label']==contacts[1]['label']:continue
        cross=0 if vertical else 1;axis=1-cross
        if abs(contacts[0]['point'][cross]-contacts[1]['point'][cross])>2:continue
        first,second=sorted(contacts,key=lambda s:s['bar_point'][axis])
        lower=math.floor(first['bar_point'][axis])+2;upper=math.ceil(second['bar_point'][axis])-1
        if complete_plate_gap_bounds:
            lower=first['bar_axis_extent'][1]+1
            upper=second['bar_axis_extent'][0]
        mid=round((first['point'][cross]+second['point'][cross])/2)
        gap=ink[lower:upper,max(0,mid-1):mid+2] if vertical else ink[max(0,mid-1):mid+2,lower:upper]
        if upper<=lower or gap.any():continue
        boxes=[s['component_bbox'] for s in contacts]
        body=([min(q[0] for q in boxes),first['bar_point'][1],max(q[2] for q in boxes),second['bar_point'][1]]
              if vertical else [first['bar_point'][0],min(q[1] for q in boxes),second['bar_point'][0],max(q[3] for q in boxes)])
        models.append(dict(kind='observed_capacitor_contacts',body_bbox=body,
                           center=[(body[0]+body[2])/2,(body[1]+body[3])/2],
                           orientation=plate['orientation'],contacts=[s['point'] for s in contacts],
                           stem_evidence=contacts,network_mutation_authorized=False))
    return models


def observe_ground_contacts(rgb, observed_ground_mask):
    mask=_binary(rgb,observed_ground_mask);ink=ink_mask(rgb).astype(bool)
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    models=[]
    for box,orientation_hint in _horizontal_ground_candidates(mask.astype(np.uint8)*255):
        a,b,c,d=map(round,box);cx=round((a+c)/2);rows=[]
        for yy in range(max(0,b),min(mask.shape[0],d)):
            if not 0<=cx<mask.shape[1] or not mask[yy,cx]:continue
            xs=np.flatnonzero(mask[yy,max(0,a):min(mask.shape[1],c)])+max(0,a)
            runs=np.split(xs,np.flatnonzero(np.diff(xs)>1)+1)
            rows.extend((yy,int(run[0]),int(run[-1])) for run in runs if len(run) and run[0]<=cx<=run[-1])
        if not rows:continue
        width=max(right-left+1 for _,left,right in rows)
        bars=[row for row in rows if row[2]-row[1]+1>=.9*width]
        ys=[row[0] for row in bars]
        if width<18 or max(ys)-min(ys)+1!=len(ys) or len(ys)>5:continue
        bar_y=float(np.median(ys));direction=-1 if orientation_hint[1]<bar_y else 1
        label=int(labels[round(bar_y),cx])
        if not label:continue
        contact=_stem(labels,stats,label,True,bar_y,direction,width)
        if contact is None or not _outside_contact(rgb,mask,ink,contact['point'],True,direction):continue
        if any(math.dist(contact['point'],m['contacts'][0])<=1 for m in models):continue
        models.append(dict(kind='observed_ground_contacts',body_bbox=list(box),
                           center=[(a+c)/2,(b+d)/2],orientation='v',
                           side='top' if direction<0 else 'bottom',contacts=[contact['point']],
                           stem_evidence=[contact],network_mutation_authorized=False))
    return models


def refine_passive_detections(detections, models):
    """Unique measured-body binding, preserving every existing literal pin ID.

    No component or hidden pin is inferred. A ground's established default Pin1
    can be materialized before the legacy power-pin stage. Ambiguous owners and
    axis conflicts abstain.
    This detached result does not authorize editing an existing answer's nets.
    """
    output=copy.deepcopy(detections)
    report=dict(updated=[],rejected=[],network_mutation_authorized=False)
    kinds={'c':'observed_capacitor_contacts','gnd':'observed_ground_contacts'}
    def area(box):return max(0,box[2]-box[0])*max(0,box[3]-box[1])
    def covers(first,second):
        intersection=[max(first[0],second[0]),max(first[1],second[1]),
                      min(first[2],second[2]),min(first[3],second[3])]
        denominator=min(area(first),area(second))
        return denominator>0 and area(intersection)/denominator>=.5
    choices={}
    for i,item in enumerate(detections):
        if item.get('type') not in kinds:continue
        choices[i]=[j for j,m in enumerate(models) if m['kind']==kinds[item['type']]
                    and covers(item.get('output_bbox') or item['bbox'],m['body_bbox'])]
    owner_count=Counter(j for matches in choices.values() for j in matches)
    for i,matches in choices.items():
        item=detections[i];cid=item['designator']
        if len(matches)!=1 or owner_count[matches[0]]!=1:
            report['rejected'].append(dict(component=cid,reason='nonunique_measured_body'))
            continue
        model=models[matches[0]];contacts=model['contacts'];pins=item.get('pins',[])
        if not pins and item['type']=='gnd' and item.get('power_tip') is not None:
            pins=[dict(number='1',name='Pin1',point=list(item['power_tip']))]
            output[i]['pins']=copy.deepcopy(pins)
        if len(pins)!=len(contacts) or not pins:
            report['rejected'].append(dict(component=cid,reason='existing_pin_inventory_conflict'))
            continue
        axis=1 if model['orientation']=='v' else 0
        if len(pins)==2:
            delta=np.subtract(pins[0]['point'],pins[1]['point'])
            if abs(delta[axis])<=abs(delta[1-axis]):
                report['rejected'].append(dict(component=cid,reason='existing_pin_axis_conflict'))
                continue
        ordered=sorted(range(len(pins)),key=lambda j:pins[j]['point'][axis])
        observed=sorted(contacts,key=lambda p:p[axis])
        for j,point in zip(ordered,observed):output[i]['pins'][j]['point']=list(point)
        output[i].update(bbox=list(model['body_bbox']),output_bbox=list(model['body_bbox']),
                         centre=list(model['center']),visible_passive_pins=True,
                         orientation=model['orientation'],observed_passive_contacts=copy.deepcopy(model))
        if item['type']=='gnd':output[i]['power_tip']=list(contacts[0])
        report['updated'].append(dict(component=cid,before=[p['point'] for p in pins],
            after=[p['point'] for p in output[i]['pins']],evidence=copy.deepcopy(model)))
    return output,report


def refine_chromatic_passives(detections, rgb):
    """Try observed dominant channels, retaining only uniquely bound primitives."""
    pixels=rgb.astype(np.int16);models=[];counts=[]
    for channel in range(3):
        others=[i for i in range(3) if i!=channel]
        mask=(pixels[:,:,channel]>np.max(pixels[:,:,others],2)+25)&(pixels[:,:,channel]>90)
        capacitors=observe_capacitor_contacts(rgb,mask,allow_inward_axial_pixel=True)
        grounds=observe_ground_contacts(rgb,mask)
        for model in capacitors+grounds:model['ink_channel']=channel
        counts.append(dict(channel=channel,capacitors=len(capacitors),grounds=len(grounds)))
        models.extend(capacitors+grounds)
        if len(models)>128:
            return copy.deepcopy(detections),dict(updated=[],rejected=[],budget_exceeded=True,
                                                   network_mutation_authorized=False)
    output,report=refine_passive_detections(detections,models)
    report['channel_model_counts']=counts
    return output,report


def annotate_passive_contact_evidence(detections, rgb):
    """Attach image observations without changing detector geometry or pins."""
    observed, review = refine_chromatic_passives(detections, rgb)
    output = copy.deepcopy(detections)
    annotated = []
    for original, measured, target in zip(detections, observed, output):
        model = measured.get('observed_passive_contacts')
        if model is None:
            continue
        target['measured_passive_evidence'] = dict(
            model=copy.deepcopy(model), original_pins=copy.deepcopy(original.get('pins', [])),
            observed_pins=copy.deepcopy(measured.get('pins', [])))
        annotated.append(original['designator'])
    return output, dict(annotated=annotated, geometry_changed=False,
                        rejected=review.get('rejected', []),
                        channel_model_counts=review.get('channel_model_counts', []),
                        budget_exceeded=review.get('budget_exceeded', False))


def compose_observed_terminal_ink(rgb, conductor_mask, detections):
    """Remove measured component interiors, retaining their actual contact ink.

    Only matching connected-component evidence is consumed. This is a binary
    observation mask, not an authorization to change a serialized network.
    """
    mask=_binary(rgb,conductor_mask).copy();original=ink_mask(rgb).astype(bool)
    if (mask&~original).any():raise ValueError('Conductor mask adds unobserved ink')
    pixels=rgb.astype(np.int16);cache={};removed=0;retained=0;considered=[]
    for device in detections:
        model=device.get('observed_passive_contacts')
        if model is None:continue
        channel=model.get('ink_channel')
        if type(channel) is not int or channel not in (0,1,2):
            raise ValueError('Component ink provenance is incomplete')
        if channel not in cache:
            own=(pixels[:,:,channel]>np.max(pixels[:,:,[i for i in range(3) if i!=channel]],2)+25)
            own&=pixels[:,:,channel]>90
            _,labels,stats,_=cv2.connectedComponentsWithStats(own.astype(np.uint8),8)
            cache[channel]=(labels,stats)
        labels,stats=cache[channel]
        for stem in model['stem_evidence']:
            label=stem['label'];x,y,xx,yy=map(int,stem['component_bbox'])
            if (not 0<label<len(stats) or stats[label][:4].tolist()!=[x,y,xx-x+1,yy-y+1]):
                raise ValueError('Measured component ink changed')
            owned=labels[y:yy+1,x:xx+1]==label
            view=mask[y:yy+1,x:xx+1];removed+=int((view&owned).sum());view[owned]=False
            vertical=model['orientation']=='v'
            cross=stem['point'][0] if vertical else stem['point'][1]
            along=round(stem['point'][1] if vertical else stem['point'][0])
            if vertical:
                contact=(labels[along,x:xx+1]==label)&original[along,x:xx+1]
                if not contact.any():raise ValueError('Measured contact ink is absent')
                mask[along,x:xx+1]|=contact;retained+=int(contact.sum())
            else:
                contact=(labels[y:yy+1,along]==label)&original[y:yy+1,along]
                if not contact.any():raise ValueError('Measured contact ink is absent')
                mask[y:yy+1,along]|=contact;retained+=int(contact.sum())
        considered.append(device['designator'])
    return mask.astype(np.uint8),dict(components=considered,removed_component_pixels=removed,
        retained_contact_pixels=retained,network_mutation_authorized=False)


def observed_terminal_side(device, pin):
    """A single-pin symbol may end on its body boundary, with a measured side."""
    model=device.get('observed_passive_contacts') or (device.get('observed_port_contact') or {}).get('contact') or {}
    if len(device.get('pins',[]))==1 and model.get('side') in ('left','right','top','bottom'):
        return model['side']
    x,y=pin['point'];a,b,c,d=device['bbox']
    return 'left' if x<a else 'right' if x>c else 'top' if y<b else 'bottom' if y>d else None
