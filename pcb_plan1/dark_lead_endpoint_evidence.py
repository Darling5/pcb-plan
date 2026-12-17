"""Read-only complete dark-red lead evidence with same-body measured peers."""
import math

import numpy as np

from .colour_role_wires import colour_masks, _owned_ic_boundary
from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .short_wire_review import raw_colour_connected


def observe_dark_owned_lead(output, rgb, origin, net, point, *, allow_array_end=False):
    if type(allow_array_end) is not bool:
        raise ValueError('Array end evidence mode must be boolean')
    reject=lambda reason:dict(accepted=False,reason=reason,prediction_mutation_authorized=False)
    if origin!=rgb.shape[0] or net not in output['nets']:
        return reject('origin_or_net_mismatch')
    masks=colour_masks(rgb);red,green,disk=masks;p=rgb.astype(np.int16)
    # Existing dark_lead_contacts policy, restricted to ownership evidence here.
    dark=(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>60)
    ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    if _owned_ic_boundary(output,net,point,ink,origin,masks) is not None:
        return reject('already_has_strong_red_ownership')
    owner=_owned_ic_boundary(output,net,point,ink,origin,(red|dark,green,disk))
    if owner is None:return reject('no_complete_dark_red_lead')
    cid,number=split_ref(owner,output['components']);b=output['components'][cid]['bbox']
    box=[b[0],origin-b[3],b[2],origin-b[1]]
    pin=output['pins'][cid]['pin_'+number]['point'];terminal=[pin['x'],origin-pin['y']]
    face=body_end(terminal,box)
    if face is None:return reject('no_unique_body_face')
    axis=0 if abs(face[0]-terminal[0])>abs(face[1]-terminal[1]) else 1
    cross=1-axis
    members={nid:parse_hypergraph(n['hyperGraph'],output['components']) for nid,n in output['nets'].items()}
    if sum(owner in refs for refs in members.values())!=1:
        return reject('ambiguous_target_membership')
    peers=[];aligned=[]
    for key,pin in output['pins'][cid].items():
        ref=cid+'.'+key.removeprefix('pin_')
        if ref==owner:continue
        q=[pin['point']['x'],origin-pin['point']['y']];qface=body_end(q,box)
        if qface is None or abs(q[axis]-terminal[axis])>2 or abs(qface[axis]-face[axis])>1:continue
        aligned.append(q)
        if not 6<=abs(q[cross]-terminal[cross])<=100:continue
        owners=[nid for nid,refs in members.items() if ref in refs]
        if len(owners)!=1:continue
        if _owned_ic_boundary(output,owners[0],q,ink,origin,masks)==ref:
            peers.append(dict(pin=ref,point=q))
    before=[q for q in peers if q['point'][cross]<terminal[cross]]
    after=[q for q in peers if q['point'][cross]>terminal[cross]]
    array_end=False
    if before and after:
        selected=[max(before,key=lambda q:q['point'][cross]),min(after,key=lambda q:q['point'][cross])]
        spacing=[abs(q['point'][cross]-terminal[cross]) for q in selected]
        if max(spacing)>2*min(spacing):return reject('inconsistent_peer_spacing')
    else:
        if not allow_array_end:return reject('no_bracketing_strong_red_peers')
        side=before or after
        if len(side)<2:return reject('no_two_strong_array_end_peers')
        selected=sorted(side,key=lambda q:abs(q['point'][cross]-terminal[cross]))[:2]
        offsets=[q['point'][cross]-terminal[cross] for q in selected]
        if (abs(abs(offsets[1]-offsets[0])-abs(offsets[0]))>2
                or any((q[cross]-terminal[cross])*offsets[0]<0 for q in aligned)):
            return reject('not_a_consecutive_extremal_array_terminal')
        for peer in selected:
            peer_face=body_end(peer['point'],box)
            if (peer_face is None or abs(math.dist(peer['point'],peer_face)-math.dist(terminal,face))>3
                    or not raw_colour_connected(red,np.zeros_like(red),[peer_face,peer['point']])):
                return reject('array_end_peer_not_complete_strong_red')
        array_end=True
    # Retain actual mixed transition pixels only at the already owned terminal,
    # as in the independent pin-transition observer. Never fill a white gap.
    yy,xx=np.indices(red.shape)
    terminal_window=(abs(xx-terminal[0])<=3)&(abs(yy-terminal[1])<=3)
    lead_ink=red|dark|(ink&terminal_window)
    if not raw_colour_connected(lead_ink,np.zeros_like(red),[face,terminal]):
        return reject('raw_dark_red_lead_disconnected')
    return dict(accepted=True,reason=('complete_dark_lead_with_measured_array_end_peers' if array_end
                                     else 'complete_dark_lead_with_measured_bracketing_peers'),
                owner=owner,point=terminal,body_face=list(face),peers=selected,
                prediction_mutation_authorized=False)
