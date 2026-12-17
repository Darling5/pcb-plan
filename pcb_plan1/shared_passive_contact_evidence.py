"""Read-only shared capacitor/resistor terminal evidence; no net or pin edits."""
import math

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .power import _red_mask
from .isolated_pin_review import no_connect_cross
from .resistor_contact_geometry import rectangular_resistor_contacts
from .short_wire_review import raw_colour_connected, colour_support
from .topology import project, segment_hits


def observe_shared_resistor_terminal(output,rgb,origin,cap_ref,cap_model,*,junctions):
    """The capacitor model must come from independent plate/contact measurement.

    A partial resistor observation proves only the existing target terminal.
    It is never used to create a resistor or assign a terminal identity.
    """
    reject=lambda reason:dict(accepted=False,reason=reason,prediction_mutation_authorized=False)
    if junctions is None or origin!=rgb.shape[0] or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return reject('context_or_image_budget')
    resolved=split_ref(cap_ref,output['components'])
    if resolved is None:return reject('unknown_capacitor_terminal')
    cid,number=resolved;cap=output['components'][cid];pins=output['pins'].get(cid,{})
    if (cap['type']!='c' or len(pins)!=2 or len(cap_model.get('contacts',[]))!=2 or
            len(cap_model.get('lead_segments',[]))!=2 or
            cap_model.get('kind')!='independent_capacitor_plate_contacts'):
        return reject('no_complete_capacitor_model')
    points={c+'.'+k.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for c,group in output['pins'].items() for k,p in group.items()}
    if cap_ref not in points or len(points)>8192:return reject('terminal_or_geometry_budget')
    assignments=[[i for i,q in enumerate(cap_model['contacts']) if math.dist(points[cid+'.'+k.removeprefix('pin_')],q)<=4]
                 for k in pins]
    if any(len(v)!=1 for v in assignments) or assignments[0]==assignments[1]:
        return reject('capacitor_contacts_not_exclusively_owned')
    target=points[cap_ref];index=min(range(2),key=lambda i:math.dist(target,cap_model['contacts'][i]))
    cap_body,cap_contact=cap_model['lead_segments'][index]
    owners={ref:[] for ref in points}
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            if ref in owners:owners[ref].append(nid)
    if len(owners[cap_ref])!=1:return reject('ambiguous_capacitor_network')
    if no_connect_cross(rgb,target,reject_ambiguous=True) is not None:
        return reject('explicit_or_ambiguous_no_connect')
    candidates=[]
    for ref,p in points.items():
        if ref==cap_ref or math.dist(p,target)>2:continue
        resolved_other=split_ref(ref,output['components'])
        if resolved_other is None:return reject('unknown_nearby_terminal_owner')
        if output['components'][resolved_other[0]].get('type')=='r':candidates.append(ref)
    if len(candidates)>8:return reject('nearby_terminal_budget')
    p=rgb.astype(np.int16);red=_red_mask(rgb)
    ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    blank=np.zeros_like(red);proposals=[]
    for ref in candidates:
        if owners[ref]!=owners[cap_ref]:continue
        rid,num=split_ref(ref,output['components']);group=output['pins'][rid]
        if len(group)!=2:continue
        if str(group['pin_'+num].get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:continue
        a,b,c,d=output['components'][rid]['bbox'];box=[a,origin-d,c,origin-b]
        model=rectangular_resistor_contacts(rgb,[(a+c)/2,origin-(b+d)/2],
                    [0,0,rgb.shape[1],rgb.shape[0]],observed_body_walls=True,allow_partial=True)
        if model is None or max(abs(x-y) for x,y in zip(model['body_bbox'],box))>3:continue
        ma,mb,mc,md=model['body_bbox']
        if any(other_id!=rid and min(mc,bx[2])>max(ma,bx[0]) and min(md,bx[3])>max(mb,bx[1])
               for other_id,component in output['components'].items()
               for bx in [[component['bbox'][0],origin-component['bbox'][3],component['bbox'][2],origin-component['bbox'][1]]]):continue
        matches=[q for q in model['contacts'] if math.dist(q['point'],points[ref])<=1]
        if len(matches)!=1:continue
        contact=matches[0]['point'];face=body_end(contact,model['body_bbox'])
        other=[points[rid+'.'+k.removeprefix('pin_')] for k in group if k!='pin_'+num]
        if len(other)!=1 or face is None:continue
        other_face=body_end(other[0],model['body_bbox'])
        if other_face is None:continue
        direction=np.asarray(contact)-face;opposite=np.asarray(other[0])-other_face
        cross=1 if abs(direction[0])>abs(direction[1]) else 0
        if np.dot(direction,opposite)>=0 or abs(contact[cross]-other[0][cross])>2:continue
        seed=(np.asarray(other_face)+6*opposite/np.linalg.norm(opposite)).tolist()
        if colour_support(red,blank,[other_face,seed])['red_support']<.8 or not raw_colour_connected(red,blank,[other_face,seed]):continue
        if math.dist(contact,cap_contact)>4 or np.dot(direction,np.asarray(cap_contact)-cap_body)>=0:continue
        if math.dist(cap_body,face)>192 or not raw_colour_connected(ink,blank,[cap_body,face]):continue
        bridge=[cap_contact,contact]
        if any(other_ref not in {cap_ref,ref} and project(q,bridge)[0]<=2 for other_ref,q in points.items()):continue
        if any(project(j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']],bridge)[0]<=2 for j in junctions):continue
        if any((segment_hits(bridge,line) or any(project(q,bridge)[0]<=2 for q in line))
               for nid,net in output['nets'].items() if nid!=owners[ref][0]
               for edge in net['edges'].values()
               for line in [[[q['x'],origin-q['y']] for q in edge]]):continue
        proposals.append(dict(capacitor_pin=cap_ref,resistor_pin=ref,net=owners[ref][0],
            capacitor_contact=cap_contact,resistor_contact=contact,resistor_body=model['body_bbox'],
            existing_pin_distance=math.dist(target,points[ref]),measured_contact_distance=math.dist(contact,cap_contact)))
    if len(proposals)!=1:return reject('no_unique_measured_shared_terminal')
    return dict(accepted=True,reason='same_net_two_measured_passive_terminals',**proposals[0],
                pin_identity_verified=False,prediction_mutation_authorized=False)
