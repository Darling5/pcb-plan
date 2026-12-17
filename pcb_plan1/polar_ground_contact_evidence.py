"""Read-only direct polar-capacitor/three-bar-ground contact evidence.

Uniform joined red leads have no visible pin seam. This proof preserves the
existing seam and identities; it never invents a measured terminal coordinate.
"""
import math

import numpy as np

from .edarace_bridge import parse_hypergraph, split_ref
from .ground_geometry import _horizontal_ground_candidates
from .isolated_pin_review import no_connect_cross
from .polar_capacitor_evidence import observe_polar_capacitor_core
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def observe_polar_ground_contact(output, rgb, origin, cap_ref, *, junctions):
    reject=lambda reason:dict(accepted=False, reason=reason,
        pin_identity_verified=False, prediction_mutation_authorized=False)
    if (junctions is None or origin != rgb.shape[0]
            or rgb.shape[0]*rgb.shape[1] > 16_000_000):
        return reject('missing_context_or_image_budget')
    components=output['components']; resolved=split_ref(cap_ref,components)
    if resolved is None:return reject('unknown_terminal')
    cid,num=resolved;cap=components[cid];group=output['pins'].get(cid,{})
    if cap.get('type')!='c' or len(group)!=2 or 'pin_'+num not in group:
        return reject('not_existing_two_terminal_capacitor')
    if any(str(p.get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}
           for p in group.values()):return reject('no_connect_terminal_name')
    boxes={key:[v['bbox'][0],origin-v['bbox'][3],v['bbox'][2],origin-v['bbox'][1]]
           for key,v in components.items()}
    points={key+'.'+k.removeprefix('pin_'):[v['point']['x'],origin-v['point']['y']]
            for key,pins in output['pins'].items() for k,v in pins.items()}
    if len(points)>8192:return reject('terminal_budget')
    box=boxes[cid];centre=[(box[0]+box[2])/2,(box[1]+box[3])/2]
    model=observe_polar_capacitor_core(rgb,centre)
    if not model['accepted']:return reject('no_complete_polar_core')
    a,b,c,d=model['body_bbox'];top,bottom=model['body_contacts']
    if not a<=centre[0]<=c or not b<=centre[1]<=d:
        return reject('core_outside_owned_centre')
    if any(key!=cid and min(c,bx[2])>max(a,bx[0]) and min(d,bx[3])>max(b,bx[1])
           for key,bx in boxes.items()):return reject('competing_core_owner')
    target=points[cap_ref]
    other=next(points[cid+'.'+k.removeprefix('pin_')] for k in group if k!='pin_'+num)
    if (target[1]<=bottom[1] or other[1]>=top[1]
            or max(abs(target[0]-bottom[0]),abs(other[0]-top[0]))>3):
        return reject('pins_not_on_opposed_core_sides')
    owners={ref:[] for ref in points}
    edges=[]
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],components):
            if ref in owners:owners[ref].append(nid)
        edges.extend((nid,[[q['x'],origin-q['y']] for q in edge]) for edge in net['edges'].values())
    if len(edges)>8192:return reject('edge_budget')
    if any(len(owners[cid+'.'+k.removeprefix('pin_')])!=1 for k in group):
        return reject('ambiguous_capacitor_membership')
    red=_red_mask(rgb);blank=np.zeros_like(red)
    pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    ground_models=_horizontal_ground_candidates(red.astype(np.uint8)*255)
    proofs=[]
    for gid,g in components.items():
        if g.get('type')!='gnd' or set(output['pins'].get(gid,{}))!={'pin_1'}:continue
        ref=gid+'.1';q=points[ref]
        if owners[ref]!=owners[cap_ref] or math.dist(q,target)>4:continue
        choices=[(gb,tip) for gb,tip in ground_models
                 if max(abs(x-y) for x,y in zip(gb,boxes[gid]))<=3 and math.dist(tip,q)<=1]
        if len(choices)!=1:continue
        gb,tip=choices[0]
        # The independent model's provisional stem extends 20px from its bar.
        # This pair is accepted only above that bar, with the existing pin seam
        # between the measured capacitor core and bar, not inside either body.
        base=[tip[0],tip[1]+20]
        left,right=math.floor(gb[0]),math.ceil(gb[2])
        rows=[yy for yy in range(round(base[1])-3,round(base[1])+4)
              if 0<=yy<red.shape[0] and red[yy,max(0,left):min(red.shape[1],right)].sum()>=.75*(right-left)]
        if not rows or np.any(np.diff(rows)!=1):continue
        base[1]=float(rows[0])
        if not bottom[1]<min(target[1],q[1])<=max(target[1],q[1])<base[1]:continue
        if not 8<=base[1]-bottom[1]<=128 or abs(base[0]-bottom[0])>3:continue
        stem=[bottom,base]
        if not raw_colour_connected(red,blank,stem):continue
        valid=True
        for yy in range(math.ceil(bottom[1])+1,math.floor(base[1])-1):
            x=round(bottom[0]+(base[0]-bottom[0])*(yy-bottom[1])/(base[1]-bottom[1]))
            if x<5 or x>=red.shape[1]-5:valid=False;break
            row=red[yy,x-4:x+5];xs=np.flatnonzero(row)
            if (not 1<=len(xs)<=5 or np.any(np.diff(xs)>1)
                    or green[yy,x-2:x+3].any()):valid=False;break
        if not valid:continue
        if (no_connect_cross(rgb,target,reject_ambiguous=True) is not None
                or no_connect_cross(rgb,q,reject_ambiguous=True) is not None):continue
        if any(r not in {cap_ref,ref} and project(p,stem)[0]<=2 for r,p in points.items()):continue
        if any(project(j['point'] if not isinstance(j['point'],dict)
                       else [j['point']['x'],j['point']['y']],stem)[0]<=2 for j in junctions):continue
        if any(key not in {cid,gid} and
               (any(bx[0]<=p[0]<=bx[2] and bx[1]<=p[1]<=bx[3] for p in stem)
                or any(segment_hits(stem,edge) for edge in (
                    [[bx[0],bx[1]],[bx[2],bx[1]]],[[bx[2],bx[1]],[bx[2],bx[3]]],
                    [[bx[2],bx[3]],[bx[0],bx[3]]],[[bx[0],bx[3]],[bx[0],bx[1]]])))
               for key,bx in boxes.items()):continue
        if any(nid!=owners[ref][0] and (segment_hits(stem,line) or any(project(p,stem)[0]<=2 for p in line))
               for nid,line in edges):continue
        proofs.append(dict(capacitor_pin=cap_ref,ground_pin=ref,net=owners[ref][0],
            core=model,ground_body=gb,ground_bar_base=base,joined_red_lead=stem,
            existing_pin_distance=math.dist(target,q),terminal_coordinate_measured=False))
    if len(proofs)!=1:return reject('no_unique_direct_ground_contact')
    return {**reject('complete_polar_core_and_three_bar_ground'), 'accepted':True, **proofs[0]}
