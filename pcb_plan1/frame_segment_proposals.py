"""Propose source rectangles from axis fragments, then remeasure original ink.

A broken contour can still have four independently measurable walls. Segment
unions propose bounds only; no gap is filled in the source/measurement mask.
No component category, printed identity, contact or wire is inferred here.
"""
import hashlib
import itertools

import cv2
import numpy as np

from .measured_terminal_banks import measured_frame
from .source_frame_verification import source_frame_masks,wall_continuations


def _axis_segments(mask,vertical):
    kernel=np.ones((9,1) if vertical else (1,9),np.uint8)
    ink=mask.astype(np.uint8)
    opened=cv2.morphologyEx(ink,cv2.MORPH_OPEN,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    if np.any(opened & ~ink):raise AssertionError('Segment proposal introduced foreground pixels')
    _,_,stats,_=cv2.connectedComponentsWithStats(opened,8)
    fragments=[]
    for x,y,w,h,area in stats[1:]:
        a,b,c,d=(x,x+w,y,y+h) if vertical else (y,y+h,x,x+w)
        if d-c<9 or d-c<4*(b-a):continue
        fragments.append(dict(band=[int(a),int(b)],span=[int(c),int(d)],pixels=int(area)))
    # Collinear fragments may be disconnected in ink. Union their coordinate
    # intervals as a hypothesis, not their pixels. Fresh wall measurement
    # below must independently establish >=90% source support and corners.
    groups=[]
    for fragment in sorted(fragments,key=lambda s:(s['band'],s['span'])):
        same=[g for g in groups if g['band']==fragment['band']]
        if same:
            g=same[0];g['span']=[min(g['span'][0],fragment['span'][0]),max(g['span'][1],fragment['span'][1])]
            g['pixels']+=fragment['pixels']
        else:groups.append(dict(fragment))
    return sorted(groups,key=lambda g:(-(g['span'][1]-g['span'][0]),g['band'],g['span']))


def observe_segment_frames(rgb,*,max_frames=128,max_segments=512,max_pairs=8192,max_rectangles=16384):
    for value,limit in [(max_frames,512),(max_segments,1024),(max_pairs,65536),(max_rectangles,65536)]:
        if type(value) is not int or not 1<=value<=limit:raise ValueError('Bounded segment proposal budgets required')
    if not isinstance(rgb,np.ndarray) or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('Source RGB uint8 pixels required')
    masks=source_frame_masks(rgb);masks['mixed']=np.logical_or.reduce(list(masks.values()))
    result=dict(regions=[],deferred=[],rectangles_tested=0,vertical_pairs_tested=0,
        image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),source_pixels_modified=False,
        identities_inferred=False,classification_required=True,electrical_contacts_authorized=False)
    found={}
    for family,mask in masks.items():
        segments={axis:_axis_segments(mask,axis=='vertical') for axis in ['vertical','horizontal']}
        for axis,items in segments.items():
            if len(items)>max_segments:result['deferred'].append(dict(family=family,axis=axis,reason='segment_budget',count=len(items)-max_segments))
        vertical=segments['vertical'][:max_segments];horizontal=segments['horizontal'][:max_segments]
        exhausted=False;family_pairs=0;family_rectangles=0
        for first,second in itertools.combinations(vertical,2):
            left,right=sorted([first,second],key=lambda s:s['band'])
            a=sum(left['band'])/2-.5;c=sum(right['band'])/2-.5
            if c-a<8:continue
            lo=max(left['span'][0],right['span'][0]);hi=min(left['span'][1],right['span'][1])
            if hi-lo<9:continue
            family_pairs+=1;result['vertical_pairs_tested']+=1
            if family_pairs>max_pairs:
                result['deferred'].append(dict(family=family,reason='vertical_pair_budget'));break
            candidates=[h for h in horizontal if lo-1<=sum(h['band'])/2-.5<=hi and h['span'][0]<=a<c<=h['span'][1]-1]
            for top,bottom in itertools.combinations(candidates,2):
                b,d=sorted([sum(top['band'])/2-.5,sum(bottom['band'])/2-.5])
                if d-b<8:continue
                family_rectangles+=1;result['rectangles_tested']+=1
                if family_rectangles>max_rectangles:
                    result['deferred'].append(dict(family=family,reason='rectangle_budget'));exhausted=True;break
                frame=measured_frame(mask,[a,b,c,d])
                if frame is None:continue
                walls=frame['walls'];key=tuple(tuple(walls[s]) for s in ['left','right','top','bottom'])
                if key in found:
                    if family not in found[key]['ink_families']:found[key]['ink_families'].append(family)
                    continue
                continuations=wall_continuations(masks['mixed'],frame)
                if len(continuations)<3:continue
                box=[sum(walls[s])/2-.5 for s in ['left','top','right','bottom']]
                found[key]=dict(bbox=box,frame=frame,ink_family=family,ink_families=[family],continuations=continuations,
                    proposal_method='source_axis_fragments_then_original_wall_measurement',category=None,reference=None,
                    electrical_contacts_authorized=False)
            if exhausted:break
    ordered=sorted(found.values(),key=lambda r:(-len(r['continuations']),-(r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]),r['bbox']))
    result['regions']=ordered[:max_frames]
    if len(ordered)>max_frames:result['deferred'].append(dict(reason='frame_budget',count=len(ordered)-max_frames))
    return result
