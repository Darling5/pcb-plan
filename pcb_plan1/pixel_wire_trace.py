"""Pixel skeleton and directional traces; unresolved junctions stop traversal."""
import math
import numpy as np


def skeletonize(mask, max_iterations=64):
    # Guo-Hall predicates checked against OpenCV ximgproc/thinning.cpp.
    # Unlike the earlier Zhang-Suen pass, preserve two-pixel diagonal strokes.
    image=np.pad(np.asarray(mask,dtype=bool),1)
    for iteration in range(max_iterations):
        changed=False
        for phase in (0,1):
            p=[image[:-2,1:-1],image[:-2,2:],image[1:-1,2:],image[2:,2:],
               image[2:,1:-1],image[2:,:-2],image[1:-1,:-2],image[:-2,:-2]]
            transitions=sum((~p[i]&(p[(i+1)%8]|p[(i+2)%8])).astype(np.uint8) for i in (0,2,4,6))
            n1=sum((p[i]|p[(i+1)%8]).astype(np.uint8) for i in (7,1,3,5))
            n2=sum((p[i]|p[(i+1)%8]).astype(np.uint8) for i in (0,2,4,6))
            count=np.minimum(n1,n2)
            block=((p[4]|p[5]|~p[7])&p[6]) if phase==0 else ((p[0]|p[1]|~p[3])&p[2])
            remove=image[1:-1,1:-1]&(count>=2)&(count<=3)&(transitions==1)&~block
            if remove.any():image[1:-1,1:-1][remove]=False;changed=True
        if not changed:return image[1:-1,1:-1].copy()
    raise ValueError('Skeleton iteration budget exhausted')


def trace_contact(skeleton, raw, point, side, max_steps=4096, *, terminal_events=(),allow_measured_bends=False):
    if skeleton.shape!=raw.shape or not 1<=max_steps<=16384:
        raise ValueError('Same-size masks and bounded traversal required')
    if type(allow_measured_bends) is not bool:raise ValueError('Measured bend policy must be boolean')
    # Events split an observed route; they never authorize merging networks.
    if not isinstance(terminal_events,(tuple,list)) or len(terminal_events)>4096:
        raise ValueError('Bounded explicit terminal events required')
    events={}
    refs=set()
    for event in terminal_events:
        ref=event.get('ref');position=event.get('point')
        if (not isinstance(ref,str) or not ref or ref in refs or
                not isinstance(position,(list,tuple)) or len(position)!=2 or
                not all(isinstance(v,(int,float)) and math.isfinite(v) for v in position)):
            raise ValueError('Unique finite terminal events required')
        ex,ey=map(round,position)
        if not 0<=ex<raw.shape[1] or not 0<=ey<raw.shape[0]:
            raise ValueError('Terminal event outside image')
        refs.add(ref);events.setdefault((ex,ey),[]).append(ref)
    delta={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}[side]
    height,width=skeleton.shape
    def present(p):return 0<=p[0]<width and 0<=p[1]<height and bool(skeleton[p[1],p[0]])
    def neighbors(p):
        x,y=p;result=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                q=(x+dx,y+dy)
                if not (dx or dy) or not present(q):continue
                if dx and dy and (present((x+dx,y)) or present((x,y+dy))):continue
                result.append(q)
        return result
    x,y=map(round,point);dx,dy=delta
    seeds={(x+d*dx-k*dy,y+d*dy+k*dx) for d in range(1,5) for k in (-1,0,1)}
    seeds=sorted((p for p in seeds if present(p)),key=lambda p:math.dist(p,point))
    if not seeds:return dict(path=[],crossings=[],reason='no_outward_stroke',network_mutation_authorized=False)
    current=seeds[0];previous=(current[0]-dx,current[1]-dy);path=[];seen=set();crossings=[];bends=[]
    reason='step_budget';junction=None
    for _ in range(max_steps):
        if current in seen:reason='loop';break
        seen.add(current);path.append(list(current))
        if len(path)>1 and current in events:
            owned=events[current]
            return dict(path=path,crossings=crossings,
                        reason='terminal_event' if len(owned)==1 else 'ambiguous_terminal_event',
                        terminal_refs=owned.copy(),junction=None,network_mutation_authorized=False)

        choices=[q for q in neighbors(current) if q!=previous]
        if len(path)==1:
            choices=[q for q in choices if (q[0]-current[0])*dx+(q[1]-current[1])*dy>=0]
        if not choices:reason='endpoint';break
        if len(choices)>1:
            vx,vy=current[0]-previous[0],current[1]-previous[1]
            forward=[q for q in choices if ((q[0]-current[0])*vx+(q[1]-current[1])*vy)
                     /math.hypot(q[0]-current[0],q[1]-current[1])/math.hypot(vx,vy)>.95]
            # A filled junction has ink away from both crossing axes. It remains
            # unresolved until the caller supplies an accepted junction policy.
            cx,cy=current
            dot=any(0<=cy+b<height and 0<=cx+a<width and raw[cy+b,cx+a]
                    for a in (-2,2) for b in (-2,2))
            if len(choices)!=3 or len(forward)!=1 or dot:
                # A rasterized filled node can leave several tiny skeleton
                # branches. Count continuous external arms rather than those
                # internal one-pixel artifacts. Four arms remain unresolved.
                def arms_at(cx,cy):
                    arms=[]
                    for ax,ay in ((1,0),(-1,0),(0,1),(0,-1)):
                        if all(any(0<=cy+k*ay+j*ax<height and 0<=cx+k*ax-j*ay<width
                                   and raw[cy+k*ay+j*ax,cx+k*ax-j*ay] for j in (-1,0,1))
                               for k in range(3,10)):
                            arms.append([ax,ay])
                    return arms
                if allow_measured_bends:
                    directions=((1,0),(-1,0),(0,1),(0,-1))
                    def ray(ax,ay,k):
                        return any(0<=cy+k*ay+j*ax<height and 0<=cx+k*ax-j*ay<width
                                   and raw[cy+k*ay+j*ax,cx+k*ax-j*ay] for j in (-1,0,1))
                    measured=[v for v in directions if all(ray(*v,k) for k in range(3,6))]
                    no_extra=not any(ray(*v,k) for v in directions if v not in measured for k in range(3,10))
                    incoming=[v for v in measured if (-vx*v[0]-vy*v[1])/math.hypot(vx,vy)>.7]
                    if len(measured)==2 and no_extra and len(incoming)==1:
                        outgoing=next(v for v in measured if v!=incoming[0])
                        following=[q for q in choices if
                                   ((q[0]-cx)*outgoing[0]+(q[1]-cy)*outgoing[1])/
                                   math.hypot(q[0]-cx,q[1]-cy)>.7]
                        if len(following)==1:
                            bends.append(list(current));previous,current=current,following[0]
                            continue
                centers=[(xx,yy,arms_at(xx,yy)) for xx in range(cx-3,cx+4) for yy in range(cy-3,cy+4)]
                four_arm=any(len(a)==4 for _,_,a in centers)
                candidates=[(xx,yy) for xx,yy,a in centers if len(a)==3]
                if not four_arm and candidates:
                    cx,cy=map(lambda v:int(round(float(v))),np.median(candidates,axis=0))
                arms=arms_at(cx,cy)
                missing=[(ax,ay) for ax,ay in ((1,0),(-1,0),(0,1),(0,-1)) if [ax,ay] not in arms]
                short_arm=any(0<=cy+k*ay+j*ax<height and 0<=cx+k*ax-j*ay<width
                              and raw[cy+k*ay+j*ax,cx+k*ax-j*ay]
                              for ax,ay in missing for k in range(5,10) for j in (-1,0,1))
                if not four_arm and len(arms)==3 and not short_arm:
                    junction=dict(kind='t_endpoint',point=[cx,cy],arms=arms)
                reason='unresolved_junction';break
            crossings.append(list(current));choices=forward
        previous,current=current,choices[0]
    return dict(path=path,crossings=crossings,reason=reason,junction=junction,network_mutation_authorized=False,
                **({'measured_bends':bends} if allow_measured_bends else {}))
