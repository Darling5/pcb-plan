"""Read-only weak-colour neck evidence next to independently measured disks.

The caller must prove its complete symbol and terminal ownership separately.
No dilation, white-gap filling, identity assignment or net mutation is performed.
"""
import math
import numpy as np
from .power import _red_mask
from .segment import ink_mask
from .terminal_junction_paths import _filled_disks


def observe_junction_neck(rgb,seed,outward):
    if list(outward) not in ([1,0],[-1,0],[0,1],[0,-1]):
        raise ValueError('Cardinal outward direction required')
    if len(seed)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in seed):
        raise ValueError('Finite measured seed required')
    h,w=rgb.shape[:2]
    if not 0<=seed[0]<w or not 0<=seed[1]<h:raise ValueError('Seed outside image')
    pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    weak=(pixels[:,:,1]>pixels[:,:,0])&(pixels[:,:,1]>pixels[:,:,2]+25)&~green
    ink=ink_mask(rgb).astype(bool)
    _,disks=_filled_disks(_red_mask(rgb))
    def continuous(a,b):
        points=np.rint(np.linspace(a,b,max(2,math.ceil(math.dist(a,b))*4+1))).astype(int)
        return all(0<=x<w and 0<=y<h and ink[y,x] for x,y in points)
    proposals=[]
    for disk in disks.values():
        centre=disk['centre'];delta=np.asarray(centre)-seed
        along=float(np.dot(delta,outward));across=abs(delta[0]*outward[1]-delta[1]*outward[0])
        if not 0<along<=20 or across>2:continue
        radius=math.ceil(max(disk['bbox'][2]-disk['bbox'][0],disk['bbox'][3]-disk['bbox'][1])/2)
        arms=[]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            for step in range(radius+1,radius+9):
                point=[round(centre[0]+step*dx),round(centre[1]+step*dy)]
                x,y=point
                if 0<=x<w and 0<=y<h and green[y,x] and continuous(centre,point):
                    arms.append([dx,dy]);break
        if len(arms)<2:continue
        choices=[]
        for y in range(max(0,round(seed[1])-4),min(h,round(seed[1])+5)):
            for x in range(max(0,round(seed[0])-4),min(w,round(seed[0])+5)):
                diff=np.asarray([x,y])-seed
                if not (0<=float(np.dot(diff,outward))<=4 and
                        abs(diff[0]*outward[1]-diff[1]*outward[0])<=1):continue
                if weak[y,x] and continuous(seed,[x,y]) and continuous([x,y],centre):
                    choices.append([x,y])
        if choices:
            point=min(choices,key=lambda p:(math.dist(p,seed),p))
            proposals.append(dict(point=point,seed=list(seed),junction=disk,
                                  strong_green_arms=arms,weak_pixels=choices))
    return dict(contact=proposals[0] if len(proposals)==1 else None,
                candidate_count=len(proposals),network_mutation_authorized=False)
