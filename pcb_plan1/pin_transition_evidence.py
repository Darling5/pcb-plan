"""Read-only raw-colour evidence at an existing outward component terminal.

This proves a local colour transition only. It does not prove device identity,
net membership, a complete wire route or permission to emit an edge.
"""
import math

import numpy as np

from .direct_contact_review import body_end
from .power import _red_mask
from .short_wire_review import raw_colour_connected


def observe_pin_colour_transition(rgb, point, box, *, wire_end=None):
    return _observe_pin_colour_transition(rgb,point,box,wire_end=wire_end)


def observe_owned_pin_bend(output,rgb,origin,ref,wire_end):
    """Compose an existing owned box terminal and one physical bend.

    Dark colour is allowed only after complete slot and measured peer proof,
    and only inside this terminal's body-to-pin corridor. No identity or net
    change is authorized by this read-only observation.
    """
    from .edarace_bridge import split_ref,parse_hypergraph
    from .dark_lead_endpoint_evidence import observe_dark_owned_lead
    from .colour_role_wires import colour_masks,_owned_ic_boundary
    reject=lambda reason:dict(accepted=False,reason=reason,prediction_mutation_authorized=False)
    if origin!=rgb.shape[0] or rgb.shape[0]*rgb.shape[1]>16_000_000:
        return reject('context_or_image_budget')
    resolved=split_ref(ref,output['components'])
    if resolved is None:return reject('unknown_terminal')
    cid,number=resolved;component=output['components'][cid]
    pin=output['pins'].get(cid,{}).get('pin_'+number)
    if component.get('type')!='box' or pin is None:return reject('not_existing_box_terminal')
    owners=[nid for nid,n in output['nets'].items() if ref in parse_hypergraph(n['hyperGraph'],output['components'])]
    if len(owners)!=1:return reject('not_unique_existing_network')
    p=pin['point'];point=[p['x'],origin-p['y']];a,b,c,d=component['bbox'];box=[a,origin-d,c,origin-b]
    proof=observe_pin_colour_transition(rgb,point,box,wire_end=wire_end)
    if proof['accepted']:
        pixels=rgb.astype(np.int16);ink=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
        if _owned_ic_boundary(output,owners[0],point,ink,origin,colour_masks(rgb))!=ref:
            return reject('no_independent_complete_owned_lead')
    else:
        dark=observe_dark_owned_lead(output,rgb,origin,owners[0],point,allow_array_end=True)
        if not dark['accepted'] or dark['owner']!=ref:return reject('no_complete_owned_dark_lead')
        proof=_observe_pin_colour_transition(rgb,point,box,wire_end=wire_end,
                                            _dark_lead=[dark['body_face'],dark['point']])
        if not proof['accepted']:return proof
        proof['dark_owned_lead_evidence']=dark
    proof.update(owner=ref,net=owners[0],pin_identity_verified=False)
    return proof


def _observe_pin_colour_transition(rgb, point, box, *, wire_end=None, _dark_lead=None):
    reject = lambda reason: dict(accepted=False, reason=reason,
                                prediction_mutation_authorized=False)
    face = body_end(point, box)
    if face is None:
        return reject('no_unique_bounded_outward_terminal')
    length = math.dist(face, point)
    direction = [(point[i]-face[i])/length for i in (0,1)]
    lead_direction=list(direction)
    if wire_end is not None:
        if (not isinstance(wire_end,(list,tuple)) or len(wire_end)!=2
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in wire_end)):
            return reject('invalid_bend_proposal')
        delta=np.asarray(wire_end)-point;reach=float(np.linalg.norm(delta))
        if not 8<=reach<=128:return reject('bend_proposal_outside_local_range')
        axis=int(np.argmax(abs(delta)));across=1-axis
        if abs(delta[across])>1:return reject('bend_proposal_not_axis_aligned')
        direction=[0.,0.];direction[axis]=1. if delta[axis]>0 else -1.
        if abs(float(np.dot(direction,lead_direction)))>.01:
            return reject('bend_not_perpendicular_to_owned_lead')
    end = [point[i]+6*direction[i] for i in (0,1)]
    left = math.floor(min(face[0], end[0]))-4
    top = math.floor(min(face[1], end[1]))-4
    right = math.ceil(max(face[0], end[0]))+5
    bottom = math.ceil(max(face[1], end[1]))+5
    if wire_end is not None:
        left=min(left,math.floor(point[0])-9);right=max(right,math.ceil(point[0])+10)
        top=min(top,math.floor(point[1])-9);bottom=max(bottom,math.ceil(point[1])+10)
    if left<0 or top<0 or right>rgb.shape[1] or bottom>rgb.shape[0]:
        return reject('outside_image')
    p = rgb[top:bottom,left:right].astype(np.int16)
    red = _red_mask(p)
    if _dark_lead is not None:
        import cv2
        corridor=np.zeros_like(red,dtype=np.uint8)
        ends=[(round(q[0]-left),round(q[1]-top)) for q in _dark_lead]
        cv2.line(corridor,*ends,1,3)
        dark=(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>60)
        red |= dark & (corridor>0)
    green = (p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25)
    chromatic = (np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    px,py = point[0]-left,point[1]-top
    yy,xx = np.indices(red.shape)
    window = (abs(xx-px)<=3)&(abs(yy-py)<=3)
    mixed = chromatic & ~red & ~green & window
    inward = np.linspace(face, point, math.ceil(length)+1)
    for x,y in inward:
        if math.dist([x,y],point)<=3: continue
        x,y=round(x-left),round(y-top)
        if not red[y-1:y+2,x-1:x+2].any():
            return reject('inward_lead_not_red')
    outward = [[round(point[0]+n*direction[0]-left),
                round(point[1]+n*direction[1]-top)] for n in range(3,7)]
    if sum(bool(green[y,x]) for x,y in outward)<3:
        return reject('outward_run_not_green')
    if wire_end is not None:
        if not chromatic[round(py),round(px)]:return reject('bend_corner_has_no_raw_ink')
        for arm in ((1,0),(-1,0),(0,1),(0,-1)):
            if list(arm)==direction:continue
            probes=[[round(px+n*arm[0]),round(py+n*arm[1])] for n in range(3,7)]
            if sum(bool(green[y,x]) for x,y in probes)>=2:
                return reject('bend_has_other_green_arm')
    local_face=[face[0]-left,face[1]-top]
    local_point=[px,py]; local_end=[end[0]-left,end[1]-top]
    if not raw_colour_connected(red|mixed,np.zeros_like(red),[local_face,local_point]):
        return reject('raw_red_lead_disconnected')
    if not raw_colour_connected(red|mixed,green,[local_point,local_end]):
        return reject('raw_outward_contact_disconnected')
    # Separate endpoint-neighbourhood tests can each pass on opposite sides of
    # a white terminal pixel. Require one actual connected component all the
    # way from the body face to the outward green run as well.
    if wire_end is None:
        if not raw_colour_connected(red|mixed,green,[local_face,local_end]):
            return reject('raw_complete_transition_disconnected')
    else:
        # One raw connected component must traverse the actual L corridor.
        # Testing the two legs separately can seed opposite sides of a gap.
        import cv2
        corridor=np.zeros_like(red,dtype=np.uint8)
        path=[tuple(map(round,q)) for q in (local_face,local_point,local_end)]
        cv2.polylines(corridor,[np.array(path,np.int32)],False,1,3)
        _,labels=cv2.connectedComponents(((red|mixed|green)&(corridor>0)).astype(np.uint8),connectivity=8)
        groups=[set(np.unique(labels[y-1:y+2,x-1:x+2]))-{0} for x,y in path]
        if len(set.intersection(*groups))!=1:return reject('raw_complete_bend_disconnected')
    return dict(accepted=True,reason=('observed_red_pin_to_green_wire_transition' if wire_end is None
                                      else 'observed_unique_right_angle_pin_transition'),
                point=list(point),body_face=list(face),outward=direction,
                measured_window=[point[0]-3,point[1]-3,point[0]+3,point[1]+3],
                mixed_pixels=[[int(x+left),int(y+top)] for y,x in np.argwhere(mixed)],
                prediction_mutation_authorized=False)
