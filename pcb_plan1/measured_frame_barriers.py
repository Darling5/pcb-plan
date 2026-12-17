"""Read-only enclosure proposals from observed rails and existing terminal paths.

Raw ink may contain dark colour blends at a border/terminal intersection. Every
border remains predominantly red, and every path must be physically continuous;
no closing, gap fill, component creation or network edits are authorized here.
"""
import math
import numpy as np
from .power import _red_mask
from .segment import ink_mask
from .short_wire_review import colour_support,raw_colour_connected
from .direct_contact_review import body_end


def revalidate_existing_frame_boxes(output,rgb,origin,proofs):
    """Recheck earlier committed frame proofs against final pins and raw ink.

    Returned boxes are physical evidence for contact checks, never replacement
    output bboxes. Any changed inventory, path, border or ownership abstains.
    """
    if origin!=rgb.shape[0] or not isinstance(proofs,list) or len(proofs)>32:
        return {}
    if rgb.shape[0]*rgb.shape[1]>16_000_000:return {}
    red=_red_mask(rgb);ink=ink_mask(rgb).astype(bool);blank=np.zeros_like(red)
    points={(cid,key):[p['point']['x'],origin-p['point']['y']]
            for cid,group in output['pins'].items() for key,p in group.items()}
    if len(points)>8192:return {}
    result={};claims={}
    for proof in proofs:
        cid=proof.get('component');claims[cid]=claims.get(cid,0)+1
    for proof in proofs:
        cid=proof.get('component');box=proof.get('bbox');paths=proof.get('terminal_paths',[])
        component=output['components'].get(cid);pins=output['pins'].get(cid,{})
        if (component is None or claims[cid]!=1 or len(pins)<3 or len(paths)!=len(pins)
                or {p.get('pin') for p in paths}!=set(pins)
                or not isinstance(box,list) or len(box)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in box)):continue
        a,b,c,d=box
        if not 0<=a<c<rgb.shape[1] or not 0<=b<d<rgb.shape[0]:continue
        old=component['bbox'];area=(old[2]-old[0])*(old[3]-old[1])
        if (area<=0 or not .5<=(c-a)*(d-b)/area<=4
                or not a<(old[0]+old[2])/2<c or not b<origin-(old[1]+old[3])/2<d):continue
        borders=[[[a,b],[c,b]],[[a,d],[c,d]],[[a,b],[a,d]],[[c,b],[c,d]]]
        if any((colour_support(red,blank,line)['red_support'] or 0)<.95
               or not raw_colour_connected(ink,blank,line) for line in borders):continue
        if any(owner!=cid and a-1<=p[0]<=c+1 and b-1<=p[1]<=d+1
               for (owner,_),p in points.items()):continue
        good=True
        for path in paths:
            point=points[cid,path['pin']];face=body_end(point,box)
            if (face is None or math.dist(point,path['point'])>1
                    or math.dist(face,path['body_point'])>1
                    or not raw_colour_connected(ink,blank,[point,face])):
                good=False;break
        if good:result[cid]=list(box)
    return {cid:box for cid,box in result.items()
            if not any(other!=cid and max(abs(x-y) for x,y in zip(box,b))<=2
                       for other,b in result.items())}


def observe_owned_frame_barriers(perception,rgb,*,max_frames=32):
    if type(max_frames) is not int or not 1<=max_frames<=32:raise ValueError('Bounded frame inventory required')
    report=dict(proofs=[],rejected=[],component_creation_authorized=False,network_mutation_authorized=False)
    wires=perception.get('wires',[])
    if len(wires)>4096 or rgb.shape[0]*rgb.shape[1]>16_000_000:return dict(report,reason='input_budget',regions=[])
    red=_red_mask(rgb);ink=ink_mask(rgb).astype(bool);blank=np.zeros_like(red);rails=[]
    def red_border(line):
        support=colour_support(red,blank,line).get('red_support')
        return support is not None and support>=.95 and raw_colour_connected(ink,blank,line)
    for line in wires:
        if len(line)!=2 or any(len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in line):continue
        a,b=line;horizontal=abs(a[1]-b[1])<=1;vertical=abs(a[0]-b[0])<=1
        if horizontal==vertical or math.dist(a,b)<12:continue
        if not red_border(line):continue
        axis=0 if horizontal else 1;lo,hi=sorted((a[axis],b[axis]));cross=(a[1-axis]+b[1-axis])/2
        rails.append((axis,lo,hi,cross))
    if len(rails)>256:return dict(report,reason='rail_budget',regions=[])
    boxes={}
    for i,(axis,lo,hi,cross) in enumerate(rails):
        for other_axis,other_lo,other_hi,other_cross in rails[i+1:]:
            if axis!=other_axis or abs(lo-other_lo)>2 or abs(hi-other_hi)>2 or abs(cross-other_cross)<12:continue
            first,last=(lo+other_lo)/2,(hi+other_hi)/2;low,high=sorted((cross,other_cross))
            box=[first,low,last,high] if axis==0 else [low,first,high,last]
            a,b,c,d=box
            borders=[[[a,b],[c,b]],[[a,d],[c,d]],[[a,b],[a,d]],[[c,b],[c,d]]]
            if any(not red_border(s) for s in borders):continue
            if not any(max(abs(x-y) for x,y in zip(box,old))<=2 for old in boxes.values()):boxes[tuple(box)]=box
    if len(boxes)>128:return dict(report,reason='candidate_budget',regions=[])
    if sum(len(pins)>=3 for pins in perception.get('pins',{}).values())>128:
        return dict(report,reason='owner_budget',regions=[])
    plans=[]
    all_pins=[(cid,[p['point']['x'],p['point']['y']]) for cid,group in perception.get('pins',{}).items() for p in group.values()]
    for cid,component in perception.get('components',{}).items():
        pins=perception.get('pins',{}).get(cid,{})
        if len(pins)<3:continue
        old=component.get('bbox');choices=[]
        if not isinstance(old,(list,tuple)) or len(old)!=4:continue
        old_area=(old[2]-old[0])*(old[3]-old[1])
        if old_area<=0:continue
        for box in boxes.values():
            a,b,c,d=box;area=(c-a)*(d-b)
            if not a<(old[0]+old[2])/2<c or not b<(old[1]+old[3])/2<d or not .5<=area/old_area<=4:continue
            if any(owner!=cid and a-1<=p[0]<=c+1 and b-1<=p[1]<=d+1 for owner,p in all_pins):continue
            paths=[]
            for key,pin in pins.items():
                point=[pin['point']['x'],pin['point']['y']];face=body_end(point,box)
                if face is None or not raw_colour_connected(ink,blank,[point,face]):break
                paths.append(dict(pin=key,point=point,body_point=list(face)))
            if len(paths)!=len(pins):continue
            if any(p['pin']!=q['pin'] and math.dist(p['body_point'],q['body_point'])<=2
                   for i,p in enumerate(paths) for q in paths[i+1:]):continue
            choices.append(dict(component=cid,bbox=list(box),terminal_paths=paths))
        if len(choices)==1:plans.append(choices[0])
        elif choices:report['rejected'].append(dict(component=cid,reason='multiple_complete_frames'))
    for plan in plans:
        if any(other is not plan and max(abs(x-y) for x,y in zip(plan['bbox'],other['bbox']))<=2 for other in plans):
            report['rejected'].append(dict(component=plan['component'],reason='competing_frame_owner'))
        else:report['proofs'].append(plan)
    if len(report['proofs'])>max_frames:return dict(report,proofs=[],regions=[],reason='frame_budget')
    report['regions']=[[a-1,b-1,c+2,d+2] for a,b,c,d in (p['bbox'] for p in report['proofs'])]
    report['reason']='ok'
    return report


def new_frame_contact_proofs(before,after,perception,extraction,rgb,owners):
    """Previously unnetworked pins need an observed outward green contact."""
    from .triangle_contacts import _owners
    from .edarace_bridge import split_ref
    from .topology import project
    added=set(_owners(after))-set(_owners(before));proofs=[]
    if not added:return proofs
    pixels=rgb.astype(np.int16);green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    ink=ink_mask(rgb).astype(bool);blank=np.zeros_like(green)
    for ref in sorted(added):
        resolved=split_ref(ref,perception['components'])
        if resolved is None or resolved[0] not in owners:return None
        cid,number=resolved;pin=perception['pins'].get(cid,{}).get('pin_'+number)
        if pin is None or str(pin.get('pinname','')).upper().replace(' ','') in {'','NC','N/C','DNC','NO_CONNECT'}:return None
        point=[pin['point']['x'],pin['point']['y']];choices=[]
        for line in extraction['segments']:
            distance,_,nearest=project(point,line)
            support=colour_support(blank,green,line).get('green_support')
            if (distance<=3 and support is not None and support>=.8 and
                    raw_colour_connected(ink,blank,[point,nearest])):
                choices.append(dict(segment=line,point=list(nearest),distance=distance))
        if not choices:return None
        proofs.append(dict(pin=ref,contact=min(choices,key=lambda q:q['distance'])))
    return proofs


def rebuild_owned_frame_barriers(rgb,texts,components,pins,pin_points,boxes,baseline,
                                  wire_settings,extraction_options,topology_settings):
    """Re-extract proven symbol enclosures, atomically preserving old pin nets."""
    from .wire import extract_segments
    from .topology import build_graph
    from .triangle_contacts import _partition_preserved
    def perception(extraction):
        return dict(coordinate_system='image_top_left',image_size=[rgb.shape[1],rgb.shape[0]],
            components=components,pins=pins,wires=extraction['segments'],connectors=extraction['connectors'],
            junctions=extraction['junctions'],logical_groups=[])
    review=observe_owned_frame_barriers(perception(baseline),rgb)
    review['committed']=[]
    unchanged=dict(extraction=baseline,extraction_options=extraction_options,report=review)
    if not review['proofs']:return unchanged
    options=dict(extraction_options)
    options['owned_regions']=[*options.get('owned_regions',[]),*review['regions']]
    trial=extract_segments(rgb,texts,boxes,pin_points,wire_settings,**options)
    before=build_graph(perception(baseline),**topology_settings)[0]
    after=build_graph(perception(trial),**topology_settings)[0]
    if not _partition_preserved(before,after,set()):
        review['rejected'].append(dict(reason='protected_pin_partition_changed'))
        return unchanged
    new_contacts=new_frame_contact_proofs(before,after,perception(trial),trial,rgb,
        {p['component'] for p in review['proofs']})
    if new_contacts is None:
        review['rejected'].append(dict(reason='unproved_newly_networked_terminal'))
        return unchanged
    review['newly_networked_terminal_contacts']=new_contacts
    review['previous_networked_pin_pairs_preserved']=True
    review['committed']=[q['component'] for q in review['proofs']]
    return dict(extraction=trial,extraction_options=options,report=review)
