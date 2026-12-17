"""Source-only filled-diode core and axial terminal observations.

Disconnected internal bars are retained as symbol parts, never bridged into
wires. Off-axis light arrows do not define the body or the pin axis.
"""
import math

import cv2
import numpy as np

from .power import _red_mask


def observe_filled_diode(rgb,bbox,*,require_green_contacts=True):
    if type(require_green_contacts) is not bool:raise ValueError('Green-contact mode must be boolean')
    height,width=rgb.shape[:2];a,b,c,d=bbox
    left,top=max(0,math.floor(a)),max(0,math.floor(b));right,bottom=min(width,math.ceil(c)),min(height,math.ceil(d))
    if not left<right or not top<bottom:return None
    red=_red_mask(rgb);crop=red[top:bottom,left:right].astype('uint8');pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    choices=[]
    for turn in range(4):
        view=np.ascontiguousarray(np.rot90(crop,turn));h,w=view.shape
        if h<12 or w<8:continue
        columns=[]
        for u in range(w):
            ys=np.flatnonzero(view[:,u])
            if len(ys)>=.6*h and ys[-1]-ys[0]+1>=.9*h:columns.append(u)
        banks=[]
        for u in columns:
            if banks and u==banks[-1][-1]+1:banks[-1].append(u)
            else:banks.append([u])
        for bank in banks:
            if len(bank)>5:continue
            axis=float(np.median(bank));_,labels,_,_=cv2.connectedComponentsWithStats(view,8)
            ids=set(int(v) for v in labels[:,bank].ravel() if v)
            ink=np.isin(labels,list(ids));profile=ink.sum(1);maximum=int(profile.max())
            if maximum<8:continue
            bands=[]
            for v in np.flatnonzero(profile>=.6*maximum):
                if bands and v==bands[-1][-1]+1:bands[-1].append(int(v))
                else:bands.append([int(v)])
            if len(bands)!=2:continue
            first,last=bands;inner=profile[first[-1]+1:last[0]]
            if len(inner)<3:continue
            slope=float(np.polyfit(np.arange(len(inner)),inner,1)[0])
            normalized=slope*len(inner)/maximum
            if abs(normalized)<.15:continue
            differences=np.diff(inner)
            direction=-1 if slope<0 else 1
            if np.mean(differences*direction>=-2)<.8:continue
            # The short bar must lie on the pointed, not the wide, triangle end.
            if slope<0 and inner[-1]>inner[0] or slope>0 and inner[0]>inner[-1]:continue
            core_start,core_end=first[0],last[-1]
            support=view[:,bank].any(1);ys=np.flatnonzero(support)
            start,end=int(ys[0]),int(ys[-1])
            if core_start-start<3 or end-core_end<3:continue
            if not support[start:core_start].all() or not support[core_end+1:end+1].all():continue
            def point(u,v):
                original_h,original_w=crop.shape
                x,y=((u,v),(original_w-1-v,u),(original_w-1-u,original_h-1-v),(v,original_h-1-u))[turn]
                return [float(left+x),float(top+y)]
            terminals=[];valid=True
            for v,step in [(start,-1),(end,1)]:
                p=point(axis,v);outside=[point(axis,v+step*k) for k in (1,2)]
                if any(not 1<=q[0]<width-1 or not 1<=q[1]<height-1 for q in outside):valid=False;break
                # A tip at the observation boundary is accepted only when the
                # actual original image ends its red stem there.
                x,y=map(round,outside[0])
                if red[y-1:y+2,x].any():
                    # Test the axial sample itself; neighbouring rows may still
                    # belong to the measured stem in a horizontal orientation.
                    if red[y,x]:valid=False;break
                if require_green_contacts and not all(green[round(q[1])-1:round(q[1])+2,round(q[0])-1:round(q[0])+2].any() for q in outside):valid=False;break
                terminals.append(p)
            if not valid:continue
            yy,xx=np.nonzero(ink[core_start:core_end+1]);min_u,max_u=int(xx.min()),int(xx.max())
            corners=[point(u,v) for u in (min_u,max_u) for v in (core_start,core_end)]
            body=[min(p[0] for p in corners),min(p[1] for p in corners),max(p[0] for p in corners)+1,max(p[1] for p in corners)+1]
            cathode=1 if slope<0 else 0
            result=dict(body_bbox=body,pins={'pin_1':dict(pinname='K',point=terminals[cathode]),
                'pin_2':dict(pinname='A',point=terminals[1-cathode])},
                slope_evidence=normalized,coordinate_system='image_top_left',kind='filled_core_axial_observation')
            if not any(all(math.dist(result['pins'][k]['point'],q['pins'][k]['point'])<=1 for k in result['pins']) for q in choices):choices.append(result)
    return choices[0] if len(choices)==1 else None
