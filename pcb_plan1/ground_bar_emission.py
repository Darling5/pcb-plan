"""Exclude fully observed ground bars from geometry, preserving electrical nets."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .edarace_bridge import parse_hypergraph
from .short_wire_review import colour_support
from .topology import project


def measured_bars(red, box):
    a,b,c,d=box
    left,top=max(0,math.floor(a)-4),max(0,math.floor(b)-4)
    right,bottom=min(red.shape[1],math.ceil(c)+4),min(red.shape[0],math.ceil(d)+4)
    patch=red[top:bottom,left:right].astype(np.uint8)
    if not patch.size or max(patch.shape)>160:
        return []
    groups={}
    for transpose in (False,True):
        view=patch.T if transpose else patch
        opened=cv2.morphologyEx(view,cv2.MORPH_OPEN,np.ones((1,8),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(opened)
        lines=[tuple(map(int,s[:4])) for s in stats[1:] if 8<=s[2]<=90 and 1<=s[3]<=5]
        for large in lines:
            x,y,w,h=large;cx=x+(w-1)/2;cy=y+(h-1)/2
            if w<18: continue
            for middle in lines:
                mx,my,mw,mh=middle;mcx=mx+(mw-1)/2;mcy=my+(mh-1)/2
                step=mcy-cy
                if not (.55<=mw/w<=.85 and abs(mcx-cx)<=2 and 3<=abs(step)<=15): continue
                for small in lines:
                    sx,sy,sw,sh=small;scx=sx+(sw-1)/2;scy=sy+(sh-1)/2
                    if not (.5<=sw/mw<=.85 and abs(scx-cx)<=2 and abs(scy-mcy-step)<=2): continue
                    bars=[]
                    for xx,yy,ww,hh in (large,middle,small):
                        pts=[[xx,yy+(hh-1)/2],[xx+ww-1,yy+(hh-1)/2]]
                        bars.append([[left+(p[1] if transpose else p[0]),
                                      top+(p[0] if transpose else p[1])] for p in pts])
                    # The three strokes themselves must fit the claimed ground body.
                    if not all(a-2<=p[0]<=c+2 and b-2<=p[1]<=d+2 for bar in bars for p in bar): continue
                    key=tuple(sorted(tuple(sorted(tuple(p) for p in bar)) for bar in bars))
                    groups[key]=bars
    return list(groups.values())


def suppress_ground_bars(output,rgb,origin,*,max_changes=32):
    if origin!=rgb.shape[0] or type(max_changes) is not int or not 0<=max_changes<=128:
        raise ValueError('Invalid ground-bar coordinate origin or budget')
    result=copy.deepcopy(output);report=dict(changes=[],rejected={},budget_exceeded=False)
    if not max_changes: return result,report
    red=_red_mask(rgb);pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]]
           for cid,c in output['components'].items()}
    pins=[(cid,[p['point']['x'],origin-p['point']['y']])
          for cid,g in output['pins'].items() for p in g.values()]
    models={cid:measured_bars(red,boxes[cid]) for cid,c in output['components'].items()
            if c['type']=='gnd' and len(output['pins'].get(cid,{}))==1}
    memberships={cid:[nid for nid,net in output['nets'].items()
                      if any(ref.startswith(cid+'.') for ref in parse_hypergraph(net['hyperGraph'],output['components']))]
                 for cid in models}
    rejected=Counter();plans=[]
    for nid,net in output['nets'].items():
        for eid,edge in net['edges'].items():
            line=[[p['x'],origin-p['y']] for p in edge]
            if len(line)!=2: continue
            claims=[]
            for cid,groups in models.items():
                if len(groups)!=1 or memberships[cid]!=[nid]: continue
                for bar in groups[0]:
                    # Raster endpoint uncertainty is bounded by measured stroke
                    # thickness, sampled off-centre to avoid the ground stem.
                    q=np.asarray(bar[0])*.75+np.asarray(bar[1])*.25
                    x,y=map(round,q)
                    if bar[0][1]==bar[1][1]:
                        profile=red[max(0,y-4):y+5,x]
                    else:
                        profile=red[y,max(0,x-4):x+5]
                    thickness=int(profile.sum())
                    if not 1<=thickness<=5: continue
                    error=min(max(math.dist(line[0],bar[0]),math.dist(line[1],bar[1])),
                              max(math.dist(line[0],bar[1]),math.dist(line[1],bar[0])))
                    if error<=max(2,thickness): claims.append((cid,bar))
            if len(claims)!=1: continue
            cid,bar=claims[0]
            colour=colour_support(red,green,line)
            if colour['red_support'] is None or colour['red_support']<.9 or colour['green_support']>.05:
                rejected['not_exclusive_red_bar']+=1;continue
            if any(project(p,line)[0]<=3 for _,p in pins):
                rejected['terminal_on_bar']+=1;continue
            if any(other!=cid and any(b[0]-2<=p[0]<=b[2]+2 and b[1]-2<=p[1]<=b[3]+2
                                     for p in line) for other,b in boxes.items()):
                rejected['competing_body']+=1;continue
            # Green at a bar would require an electrical ownership decision.
            if any(green[max(0,round(p[1])-3):round(p[1])+4,
                         max(0,round(p[0])-3):round(p[0])+4].any()
                   for p in np.linspace(*line,math.ceil(math.dist(*line))+1)):
                rejected['green_contact_on_bar']+=1;continue
            plans.append(dict(net=nid,edge=eid,component=cid,bar=bar,three_bars=models[cid][0]))
    report['rejected']=dict(rejected)
    if len(plans)>max_changes:
        report['budget_exceeded']=True;return result,report
    for plan in plans:
        del result['nets'][plan['net']]['edges'][plan['edge']]
    report['changes']=plans
    return result,report
