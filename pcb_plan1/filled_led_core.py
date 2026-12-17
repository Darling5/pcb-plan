"""Read-only filled diode core evidence with attached emission ink.

The caller must already own an LED candidate and validate its wire contacts.
Side ink alone never establishes a component type or an electrical terminal.
"""
import math
import numpy as np
from .power import _red_mask


def paired_stem_filled_core(rgb, bbox):
    if (not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or any(
            type(v) not in (int,float) or not math.isfinite(v) for v in bbox)):
        return None
    height,width=rgb.shape[:2]
    left,top=map(math.floor,bbox[:2]);right,bottom=map(math.ceil,bbox[2:])
    if not (1<=left<right<width-1 and 1<=top<bottom<height-1
            and 12<=min(right-left,bottom-top) and max(right-left,bottom-top)<=160):
        return None
    red=_red_mask(rgb);crop=red[top:bottom,left:right];choices=[]
    for vertical in (True,False):
        view=crop if vertical else crop.T
        occupied=np.flatnonzero(view.any(axis=1))
        if not len(occupied):continue
        first,last=int(occupied[0]),int(occupied[-1])
        thin=[]
        for side,start,direction in ((0,first,1),(1,last,-1)):
            rows=[]
            for v in range(start,last+1 if direction>0 else first-1,direction):
                columns=np.flatnonzero(view[v])
                if not 1<=len(columns)<=3 or columns[-1]-columns[0]+1!=len(columns):break
                rows.append((v,float(columns.mean())))
            thin.append(rows)
        if any(not 3<=len(rows)<=64 for rows in thin):continue
        centres=[u for rows in thin for _,u in rows];axis=float(np.median(centres))
        if max(abs(u-axis) for u in centres)>1:continue
        start,end=thin[0][-1][0]+1,thin[1][-1][0]-1
        if not 4<=end-start+1<=80:continue
        floor,ceil=math.floor(axis),math.ceil(axis)
        spans=[];runs=[]
        for v in range(start,end+1):
            row=view[v]
            if not row[floor:ceil+1].all():break
            lo,hi=floor,ceil
            while lo>0 and row[lo-1]:lo-=1
            while hi+1<len(row) and row[hi+1]:hi+=1
            radius=min(axis-lo,hi-axis)
            spans.append(2*radius+1);runs.append((lo,hi))
        if len(spans)!=end-start+1:continue
        broad=max(spans)
        if not 8<=broad<=80 or min(spans[0],spans[-1])<.75*broad:continue
        # This path specifically resolves emission ink outside the core. It
        # must not broaden the ordinary hook/rectangle recognition policy.
        extra=sum(int(np.count_nonzero(view[v] &
                  (np.abs(np.arange(view.shape[1])-axis)>broad/2+2)))
                  for v in range(start,end+1))
        if not 8<=extra<=broad*broad:continue
        side_counts=[0,0];side_branch=False
        for v in range(start,end+1):
            for side in (0,1):
                indices=np.flatnonzero(view[v] & ((np.arange(view.shape[1])<axis-broad/2-2)
                    if side==0 else (np.arange(view.shape[1])>axis+broad/2+2)))
                side_counts[side]+=len(indices)
                if len(indices):
                    groups=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
                    if max(map(len,groups))>max(4,.4*broad):side_branch=True
        if side_branch or min(side_counts)>=3:continue
        for cathode_first in (True,False):
            widths=spans if cathode_first else spans[::-1]
            bar=0
            while bar<len(widths) and widths[bar]>=.8*broad:bar+=1
            triangle=np.asarray(widths[bar:],dtype=float)
            if (not 1<=bar<=max(3,.2*broad) or len(triangle)<4
                    or triangle[0]>.4*broad or triangle[-1]<.75*broad
                    or len(set(triangle))<3 or (np.diff(triangle)<-2).any()
                    or (np.diff(triangle)>max(3,.35*broad)).any()
                    or not .35<=triangle.mean()/broad<=.8):continue
            bar_index=0 if cathode_first else -1
            lo,hi=runs[bar_index]
            if abs((lo+hi)/2-axis)>1.5 or hi-lo+1>1.3*broad:continue
            def point(u,v):
                return [float(left+u if vertical else left+v),
                        float(top+v if vertical else top+u)]
            # A tight cluster boundary is not permission to truncate a lead.
            complete=True
            for v in (first-1,last+1):
                for u in range(math.floor(axis)-1,math.ceil(axis)+2):
                    x,y=map(round,point(u,v))
                    if not (0<=x<width and 0<=y<height) or red[y,x]:complete=False
            if not complete:continue
            body_corners=[point(u,v) for u in (lo,hi) for v in (start,end)]
            a,b=[int(min(p[i] for p in body_corners)) for i in (0,1)]
            c,d=[int(max(p[i] for p in body_corners))+1 for i in (0,1)]
            pixels=rgb[b:d,a:c].astype(np.int16)
            if ((pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)).any():continue
            _,symbol_columns=np.nonzero(view[start:end+1])
            symbol_corners=[point(u,v) for u in (int(symbol_columns.min()),int(symbol_columns.max()))
                            for v in (start,end)]
            symbol_bbox=[int(min(p[i] for p in symbol_corners)) for i in (0,1)]+[
                         int(max(p[i] for p in symbol_corners))+1 for i in (0,1)]
            ends=[dict(point=point(axis,first),body_point=point(axis,start),lead_pixels=len(thin[0])),
                  dict(point=point(axis,last),body_point=point(axis,end),lead_pixels=len(thin[1]))]
            if not cathode_first:ends.reverse()
            rotation=(0 if cathode_first else 2) if vertical else (3 if cathode_first else 1)
            choices.append(dict(body_bbox=[a,b,c,d],symbol_bbox=symbol_bbox,rotation=rotation,
                pins={'pin_1':dict(pinname='K',**ends[0]),'pin_2':dict(pinname='A',**ends[1])},
                kind='filled_led_evidence',core_model='paired_stems_symmetric_triangle',
                coordinate_system='image_top_left',emission_side_pixels=extra,
                triangle_profile=triangle.tolist()))
    return choices[0] if len(choices)==1 else None
