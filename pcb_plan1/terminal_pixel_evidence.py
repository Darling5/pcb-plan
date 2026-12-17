"""Export measured passive-terminal prefixes for a future skeleton event graph.

Consumes upstream contact models, never serialized answer coordinates alone.
No prediction edits, inferred net membership, or conductor-mask expansion.
"""
import math
import numpy as np
from .segment import ink_mask
from .observed_passive_contacts import observed_terminal_side
from .pixel_branch_networks import _prefix,DIRECTIONS


def export_measured_terminal_prefixes(detections,rgb,conductor_mask):
    mask=np.asarray(conductor_mask)
    if mask.shape!=rgb.shape[:2] or not np.isin(mask,(0,1)).all():
        raise ValueError('Same-size observed binary conductor mask required')
    raw=ink_mask(rgb).astype(bool);accepted=[];rejected=[]
    for device in detections:
        cid=device.get('designator');model=device.get('observed_passive_contacts') or {}
        if model.get('kind') not in ('observed_capacitor_contacts','observed_ground_contacts'):continue
        contacts=model.get('contacts',[])
        for pin in device.get('pins',[]):
            ref=str(cid)+'.'+str(pin['number']);point=pin['point']
            if sum(math.dist(point,c)<.01 for c in contacts)!=1:
                rejected.append(dict(ref=ref,reason='not_unique_measured_contact'));continue
            side=observed_terminal_side(device,pin)
            if side is None:
                rejected.append(dict(ref=ref,reason='no_measured_outward_side'));continue
            x,y=map(round,point);dx,dy=DIRECTIONS[side];paths=[]
            for step in range(1,5):
                for offset in (-1,0,1):
                    xx,yy=x+step*dx-offset*dy,y+step*dy+offset*dx
                    if 0<=xx<mask.shape[1] and 0<=yy<mask.shape[0] and mask[yy,xx]:
                        path=_prefix(raw,point,(xx,yy),side,4)
                        if path is not None:paths.append(path)
                if paths:break
            endpoints={tuple(p[-1]) for p in paths}
            if len(endpoints)!=1:
                rejected.append(dict(ref=ref,reason='no_unique_contiguous_conductor_contact'));continue
            path=paths[0]
            accepted.append(dict(ref=ref,point=list(point),side=side,path=path,
                                 conductor_contact=path[-1],source_kind=model['kind']))
    # A shared pixel cannot silently acquire two terminal identities.
    owners={}
    for row in accepted:owners.setdefault(tuple(row['conductor_contact']),[]).append(row['ref'])
    unique=[]
    for row in accepted:
        if len(owners[tuple(row['conductor_contact'])])!=1:
            rejected.append(dict(ref=row['ref'],reason='shared_terminal_contact'))
        else:unique.append(row)
    return dict(terminals=unique,rejected=rejected,network_mutation_authorized=False)
