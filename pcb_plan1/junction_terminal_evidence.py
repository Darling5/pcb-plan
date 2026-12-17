"""Read-only proof of a red component lead ending inside a filled junction."""
import math

import numpy as np

from .power import _red_mask
from .raw_junction_disks import attached_junction_centre
from .short_wire_review import raw_colour_connected
from .topology import project


def observe_junction_terminal(rgb,body,rim):
    reject=lambda reason:dict(accepted=False,reason=reason,prediction_mutation_authorized=False)
    if rgb.shape[0]*rgb.shape[1]>16_000_000 or not 8<=math.dist(body,rim)<=128:
        return reject('lead_or_image_budget')
    p=rgb.astype(np.int16);red=_red_mask(rgb)
    green=(p[:,:,1]>p[:,:,0]+25)&(p[:,:,1]>p[:,:,2]+25)
    node=attached_junction_centre(red,green,rim)
    if node is None:return reject('no_independent_filled_junction')
    centre=node['point'];distance,t,_=project(centre,[body,rim])
    if distance>2 or not 0<t<=1 or math.dist(body,centre)<8:
        return reject('junction_not_at_outward_lead_end')
    radius=math.ceil(node['core_radius'])
    if math.dist(centre,rim)>radius+2:return reject('rim_outside_measured_node')
    ink=(np.maximum(p[:,:,0],p[:,:,1])>p[:,:,2]+25)&(p.max(axis=2)-p.min(axis=2)>25)
    yy,xx=np.indices(red.shape)
    window=(abs(xx-centre[0])<=radius+2)&(abs(yy-centre[1])<=radius+2)
    lead_ink=red|(ink&~green&window)
    if not raw_colour_connected(lead_ink,np.zeros_like(red),[body,centre]):
        return reject('raw_red_lead_not_connected_to_node')
    arms=[]
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        for step in range(radius+2,radius+8):
            q=[round(centre[0]+dx*step),round(centre[1]+dy*step)];x,y=q
            if not 0<=x<rgb.shape[1] or not 0<=y<rgb.shape[0]:continue
            if green[y,x] and raw_colour_connected(ink,np.zeros_like(red),[centre,q]):
                arms.append(dict(direction=[dx,dy],green_point=q));break
    if len(arms)<2:return reject('fewer_than_two_independent_green_arms')
    return dict(accepted=True,reason='complete_red_lead_to_filled_junction',point=centre,
                body_point=list(body),observed_rim=list(rim),junction=node,green_arms=arms,
                prediction_mutation_authorized=False)
