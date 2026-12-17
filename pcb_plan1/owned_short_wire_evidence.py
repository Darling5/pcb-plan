"""Read-only composition of existing net, pin, junction and raw wire proofs."""
import math
import copy

import numpy as np

from .pin_transition_evidence import observe_pin_colour_transition
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .topology import project
from .short_wire_review import (net_geometry, network_evidence, world_segment,
                                wire_error, raw_colour_connected,
                                endpoint_has_wire_contact)


def observe_owned_short_wire(output, rgb, segment, origin, *, owned_frame_boxes=None,
                             owned_pin_bends=False):
    if type(owned_pin_bends) is not bool:raise ValueError('Owned pin bend mode must be boolean')
    reject = lambda reason: dict(accepted=False, reason=reason,
                                prediction_mutation_authorized=False)
    points = np.asarray(segment, dtype=float)
    if points.shape != (2,2) or not np.isfinite(points).all():
        return reject('invalid_segment')
    length = math.dist(*points)
    if not 8 <= length < 32:
        return reject('outside_short_wire_range')
    if min(abs(points[0]-points[1])) > 1:
        return reject('not_axis_aligned')
    world = world_segment(segment, origin); geometry = net_geometry(output)
    network = network_evidence(world, geometry)
    if network['network_state'] != 'same_unique_network_uncovered':
        return reject(network['network_state'])
    if any(wire_error(world, edge)<=5 for item in geometry.values() for edge in item['edges']):
        return reject('existing_endpoint_equivalent')
    boxes = {cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
             for cid,c in output['components'].items()}
    samples = np.rint(np.linspace(*points,math.ceil(length)+1)).astype(int)
    xs,ys=samples.T
    if (xs<0).any() or (ys<0).any() or (xs>=rgb.shape[1]).any() or (ys>=rgb.shape[0]).any():
        return reject('outside_image')
    for a,b,c,d in boxes.values():
        if ((xs>=a)&(xs<=c)&(ys>=b)&(ys<=d)).any():
            return reject('component_body_intersection')
    pins=[(cid,key,[p['point']['x'],origin-p['point']['y']])
          for cid,group in output.get('pins',{}).items() for key,p in group.items()]
    if len(pins)>8192 or len(boxes)>4096:
        return reject('geometry_budget')
    if any(project(p,points)[0]<=3 and all(math.dist(p,end)>3 for end in points)
           for _,_,p in pins):
        return reject('another_terminal_inside_wire')
    proofs=[]
    for index,point in enumerate(points):
        candidates=[(cid,key,p) for cid,key,p in pins if math.dist(point,p)<=3]
        if len(candidates)>1: return reject('ambiguous_endpoint_terminal')
        if not candidates: continue
        cid,key,p=candidates[0]
        if cid not in boxes: continue
        name=output['pins'][cid][key].get('pinname','')
        if str(name).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:
            return reject('explicit_no_connect_terminal')
        contact_box=(owned_frame_boxes or {}).get(cid,boxes[cid])
        proof=observe_pin_colour_transition(rgb,p,contact_box)
        if not proof['accepted'] and owned_pin_bends:
            from .pin_transition_evidence import observe_owned_pin_bend
            proof=observe_owned_pin_bend(output,rgb,origin,
                cid+'.'+key.removeprefix('pin_'),points[1-index].tolist())
        if not proof['accepted']: continue
        if owned_frame_boxes and cid in owned_frame_boxes:
            proof['contact_body_evidence']=dict(kind='revalidated_existing_complete_frame',bbox=list(contact_box))
        delta=points[1-index]-p; outward=proof['outward']
        if np.dot(delta,outward)<=0 or abs(delta[0]*outward[1]-delta[1]*outward[0])>2:
            return reject('wire_not_outward_from_terminal')
        proofs.append(dict(pin=cid+'.'+key.removeprefix('pin_'),proof=proof))
    if not proofs: return reject('no_owned_pin_transition_proof')
    left=max(0,math.floor(min(xs))-24);top=max(0,math.floor(min(ys))-24)
    right=min(rgb.shape[1],math.ceil(max(xs))+25);bottom=min(rgb.shape[0],math.ceil(max(ys))+25)
    p=rgb[top:bottom,left:right].astype(np.int16);red=_red_mask(p)
    green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25)
    chromatic=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    windows=np.zeros_like(red); mixed=np.zeros_like(red);local=samples-[left,top]
    _,disks=raw_junction_disks(red)
    for disk in disks.values():
        a,b,c,d=disk['bbox']
        if not ((local[:,0]>=a-2)&(local[:,0]<c+2)&(local[:,1]>=b-2)&(local[:,1]<d+2)).any():continue
        windows[max(0,b-2):d+2,max(0,a-2):c+2]=True
    mixed |= chromatic & windows & ~red & ~green
    for row in proofs:
        a,b,c,d=row['proof']['measured_window']
        yy,xx=np.indices(red.shape)
        windows |= (xx+left>=a)&(xx+left<=c)&(yy+top>=b)&(yy+top<=d)
        for x,y in row['proof']['mixed_pixels']:
            if left<=x<right and top<=y<bottom: mixed[y-top,x-left]=True
    x,y=local.T; interior=~windows[y,x]
    if interior.sum()<3 or float(green[y[interior],x[interior]].mean())<.5:
        return reject('no_visible_green_wire_interior')
    line=(points-[left,top]).tolist()
    if not raw_colour_connected(red|mixed,green,line):
        return reject('raw_complete_wire_disconnected')
    if not all(endpoint_has_wire_contact(red,green,line[i],line[1-i]) for i in (0,1)):
        return reject('endpoint_without_wire_contact')
    return dict(accepted=True,reason='same_net_owned_pin_and_complete_wire_pixels',
                net=network['endpoint_net_contacts'][0][0],pin_proofs=proofs,
                interior_pixel_count=int(interior.sum()),
                wire_interior_green_fraction=float(green[y[interior],x[interior]].mean()),
                prediction_mutation_authorized=False)


def restore_owned_short_connectors(output, rgb, connectors, origin, *, max_changes=16,
                                   owned_frames=None,owned_pin_bends=False):
    """Emit only complete owned-wire proofs after geometry has stabilized."""
    if type(max_changes) is not int or not 0<=max_changes<=32:
        raise ValueError('max_changes must be an integer in [0,32]')
    if type(owned_pin_bends) is not bool:raise ValueError('Owned pin bend mode must be boolean')
    result=copy.deepcopy(output); proposals=[]; rejected=[]
    if len(connectors)>4096:
        return result,dict(added=[],rejected=[dict(reason='connector_budget')])
    frame_boxes=None
    if owned_frames is not None:
        from .measured_frame_barriers import revalidate_existing_frame_boxes
        frame_boxes=revalidate_existing_frame_boxes(output,rgb,origin,owned_frames)
    attempts=0
    for line in sorted(connectors):
        if not 8<=math.dist(*line)<32:continue
        if attempts>=128:
            rejected.append(dict(reason='proof_budget'));break
        attempts+=1;world=world_segment(line,origin)
        if any(wire_error(world,p['segment'])<=5 for p in proposals):continue
        proof=observe_owned_short_wire(output,rgb,line,origin,
            **({'owned_frame_boxes':frame_boxes} if frame_boxes else {}),
            **({'owned_pin_bends':True} if owned_pin_bends else {}))
        if not proof['accepted']:
            rejected.append(dict(segment=line,reason=proof['reason']));continue
        proposals.append(dict(net=proof['net'],segment=world,image_segment=line,proof=proof))
    if len(proposals)>max_changes:
        return result,dict(added=[],rejected=rejected+[dict(reason='change_budget')])
    for row in proposals:
        edges=result['nets'][row['net']]['edges'];index=1
        while 'edge_'+str(index) in edges:index+=1
        edges['edge_'+str(index)]=[dict(x=x,y=y) for x,y in row['segment']]
    return result,dict(added=proposals,rejected=rejected)
