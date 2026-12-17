"""Bounded literal text observations above measured straight wire runs."""
import math
import re
from collections import defaultdict,Counter
import cv2
import numpy as np

from .gray_net_labels import valid_label


def _endpoint_word_bounds(rgb,left,right,y,pitch):
    """A unique measured neutral word beside a short wire endpoint."""
    a=max(0,left-220);c=min(rgb.shape[1],right+221)
    b=max(0,y-round(.85*pitch));d=min(rgb.shape[0],y+1)
    if a>=c or b>=d:return None
    pixels=rgb[b:d,a:c].astype(np.int16)
    neutral=((pixels.max(axis=2)-pixels.min(axis=2)<=25)&(pixels.max(axis=2)<225)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(neutral,8)
    glyphs=[]
    for x,z,w,h,area in stats[1:]:
        if area>=2 and 1<=h<=45 and 1<=w<=2*pitch:
            glyphs.append([int(a+x),int(b+z),int(a+x+w),int(b+z+h),int(area)])
    groups=[]
    for glyph in sorted(glyphs):
        if groups and glyph[0]-max(g[2] for g in groups[-1])<=.75*pitch:
            groups[-1].append(glyph)
        else:groups.append([glyph])
    choices=[];tol=max(4,.25*pitch)
    for group in groups:
        x=min(g[0] for g in group);z=min(g[1] for g in group)
        w=max(g[2] for g in group);h=max(g[3] for g in group)
        if (len(group)<2 or sum(g[4] for g in group)<12 or not 1.1*(h-z)<=w-x<=220):continue
        if ((w<=left+tol and abs(left-w)<=tol) or
                (x>=right-tol and abs(x-right)<=tol)):
            choices.append([x,z,w,h])
    return choices[0] if len(choices)==1 else None


def _horizontal_label_views(rgb, path, pitch, *, label_hint=None):
    if not math.isfinite(pitch) or not 8<=pitch<=64 or len(path)>16384:
        raise ValueError('Measured spacing and bounded trace required')
    runs=[]
    for p in path:
        if not runs or p[1]!=runs[-1][-1][1] or abs(p[0]-runs[-1][-1][0])!=1:runs.append([])
        runs[-1].append(p)
    if not runs:return None
    run=max(runs,key=len)
    y=run[0][1];left=min(p[0] for p in run);right=max(p[0] for p in run)
    endpoint_word=False
    if label_hint is None:
        if len(run)<48:
            if len(run)<8:return None
            bounds=_endpoint_word_bounds(rgb,left,right,y,pitch)
            if bounds is None:return None
            a=max(0,bounds[0]-2);c=min(rgb.shape[1],bounds[2]+2);endpoint_word=True
        else:a=max(0,left+5);c=min(rgb.shape[1],right+2)
    else:
        if not isinstance(label_hint,dict):return None
        bounds=label_hint.get('bbox');score=label_hint.get('score')
        if (len(run)<8 or not valid_label(label_hint.get('text')) or
                type(score) not in (int,float) or not math.isfinite(score) or not .95<=score<=1
                or not isinstance(bounds,(list,tuple)) or len(bounds)!=4
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds)):return None
        x1,y1,x2,y2=bounds;tol=max(4,.25*pitch)
        if not (0<x2-x1<=220 and 0<y2-y1<=45 and abs(y2-y)<=.5*pitch):return None
        a=max(0,math.floor(x1)-2);c=min(rgb.shape[1],math.ceil(x2)+2)
    # Retain baseline glyphs (notably underscores). Coloured wire pixels are
    # removed below; cropping them out also cropped real neutral characters.
    b=max(0,y-round(.85*pitch));d=min(rgb.shape[0],y+1)
    if b>=d or a>=c:return None
    patch=rgb[b:d,a:c].copy();pixels=patch.astype(np.int16)
    achromatic=(pixels.max(axis=2)-pixels.min(axis=2)<=25)&(pixels.max(axis=2)<225)
    patch[~achromatic]=255
    if int(achromatic.sum())<12:return None
    if label_hint is not None or endpoint_word:
        tol=max(4,.25*pitch)
        # OCR boxes can include a few wire pixels. Establish ownership from
        # the actual neutral glyph edges without enlarging the contact limit.
        columns=np.flatnonzero(achromatic.any(axis=0))
        glyph_left=a+int(columns[0]);glyph_right=a+int(columns[-1])+1
        if not (abs(glyph_right-left)<=tol and glyph_left<left or
                abs(glyph_left-right)<=tol and glyph_right>right):return None
    patch=cv2.copyMakeBorder(patch,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
    return dict(bbox=[a,b,c,d],views=[cv2.resize(patch,None,fx=4,fy=4,interpolation=m)
                                   for m in (cv2.INTER_CUBIC,cv2.INTER_NEAREST)])


def label_views(rgb,path,pitch,*,label_hint=None):
    """Read in wire coordinates, retaining source-coordinate crop evidence."""
    direct=_horizontal_label_views(rgb,path,pitch,label_hint=label_hint)
    if direct is not None:return direct
    height,width=rgb.shape[:2];choices=[]
    for turn in (1,2,3):
        rotated=np.rot90(rgb,turn)
        transformed=[[y,width-1-x] if turn==1 else
                     [width-1-x,height-1-y] if turn==2 else [height-1-y,x] for x,y in path]
        hint=label_hint
        if hint is not None:
            if not isinstance(hint,dict):continue
            box=hint.get('bbox')
            if (not isinstance(box,(list,tuple)) or len(box)!=4 or any(
                    type(v) not in (int,float) or not math.isfinite(v) for v in box)):continue
            a,b,c,d=box
            hint=dict(hint,bbox=[b,width-c,d,width-a] if turn==1 else
                      [width-c,height-d,width-a,height-b] if turn==2 else [height-d,a,height-b,c])
        result=_horizontal_label_views(rotated,transformed,pitch,label_hint=hint)
        if result is None:continue
        a,b,c,d=result['bbox']
        result['bbox']=[width-d,a,width-b,c] if turn==1 else (
            [width-c,height-d,width-a,height-b] if turn==2 else [b,height-c,d,height-a])
        result['view_rotation']=90*turn
        choices.append(result)
    return choices[0] if len(choices)==1 else None


def literal_label(readings):
    if len(readings)!=2:return None
    first,second=readings
    text=first.get('text')
    if (text!=second.get('text') or not valid_label(text) or
            any(type(r.get('score')) not in (int,float) or not math.isfinite(r['score'])
                or not .9<=r['score']<=1 for r in readings)):
        return None
    return text


_GPIO_NUMERIC_LABEL = re.compile(r"GPI[O0]([0-9O]{1,3})(\\[A-Z][A-Z0-9_]*)?")


def canonical_gpio_label(text):
    """Normalize ambiguous glyphs in the GPIO prefix and numeric index."""
    match = _GPIO_NUMERIC_LABEL.fullmatch(text)
    if match is None:
        return None
    index, suffix = match.groups()
    return "GPIO" + index.replace("O", "0") + (suffix or "")


def gpio_numeric_label_candidate(reading_pairs):
    """Read the GPIO index using its numeric position, without authorizing a net merge."""
    labels = set()
    for pair in reading_pairs:
        if len(pair) != 2:
            continue
        words = []
        for reading in pair:
            score = reading.get("score")
            text = reading.get("text")
            if (type(score) not in (float, int) or not .94 <= score <= 1
                    or not isinstance(text, str)):
                break
            label = canonical_gpio_label(text)
            if label is None:
                break
            words.append(label)
        if len(words) == 2 and words[0] == words[1]:
            labels.add(words[0])
    if len(labels) == 1:
        return next(iter(labels))
    return None


def trace_label_routes(skeleton,raw,point,side):
    """Read through a measured bend, then at most one proven T branch."""
    from .pixel_wire_trace import trace_contact
    from .pixel_branch_networks import _prefix,DIRECTIONS
    from .pixel_network_output import _raw_tail
    initial=trace_contact(skeleton,raw,point,side,allow_measured_bends=True);routes=[initial]
    junction=initial.get('junction') or {};path=initial['path']
    if (initial['reason']!='unresolved_junction' or junction.get('kind')!='t_endpoint'
            or len(junction.get('arms',[]))!=3 or len(path)<2):return routes
    centre=junction['point'];vx,vy=path[-1][0]-path[-2][0],path[-1][1]-path[-2][1]
    try:tail=_raw_tail(raw,path[-1],centre)
    except ValueError:return routes
    for arm in junction['arms']:
        if (-vx*arm[0]-vy*arm[1])/math.hypot(vx,vy)>.7:continue
        direction=next((key for key,value in DIRECTIONS.items() if tuple(arm)==value),None)
        if direction is None:continue
        branch=trace_contact(skeleton,raw,centre,direction,allow_measured_bends=True)
        if not branch['path']:continue
        prefix=_prefix(raw,centre,tuple(branch['path'][0]),direction,4)
        if prefix is None:continue
        routes.append(dict(branch,path=path+tail[1:]+prefix[1:]+branch['path'][1:],
            crossings=initial['crossings']+branch['crossings'],
            branch_proof=dict(kind='t_endpoint',point=list(centre),arm=list(arm),
                              prefix=prefix,branch_depth=1)))
    return routes


def group_literal_observations(observations):
    identities=defaultdict(set)
    for row in observations:
        if row.get('eligible_label'):identities[row['member']].add(row['eligible_label'])
    conflicted={member for member,names in identities.items() if len(names)!=1}
    groups=defaultdict(set)
    for row in observations:
        if row.get('eligible_label') and row['member'] not in conflicted:
            groups[row['eligible_label']].add(row['member'])
    return {k:sorted(v) for k,v in groups.items() if len(v)>=2},sorted(conflicted)


def committed_passive_terminals(item):
    """Reuse committed contact geometry, never infer a route from a prefix."""
    proof=item.get('measured_terminal_routes')
    if (item.get('type') not in ('led','d','r','c','l') or item.get('visible_passive_pins') is not True
            or not isinstance(proof,dict) or proof.get('kind')!='committed_owned_contacts'
            or proof.get('reference')!=item.get('designator')):return []
    box=item.get('bbox');stored=proof.get('bbox')
    finite=lambda values,n:isinstance(values,(list,tuple)) and len(values)==n and all(
        type(v) in (int,float) and math.isfinite(v) for v in values)
    if not finite(box,4) or not finite(stored,4) or any(abs(a-b)>1e-6 for a,b in zip(box,stored)):return []
    a,b,c,d=box
    if not a<c or not b<d:return []
    pins=item.get('pins',[]);evidence=proof.get('pins')
    if not isinstance(evidence,dict) or len(pins)!=2 or len(evidence)!=2:return []
    result=[];seen=set()
    for pin in pins:
        key=str(pin.get('number'));row=evidence.get(key)
        if key in seen or not isinstance(row,dict):return []
        seen.add(key);point=pin.get('point');end=row.get('point');start=row.get('body_point')
        if (not all(finite(v,2) for v in (point,end,start)) or
                math.dist(point,end)>1e-6 or row.get('contact_kind') not in
                ('green_transition','visible_pin_contact')):return []
        x,y=point;u,v=start;dx,dy=x-u,y-v
        if abs(dx)<=1 and dy<=-3 and abs(v-b)<=1 and a<=u<=c:side='top';pitch=c-a
        elif abs(dx)<=1 and dy>=3 and abs(v-d)<=1 and a<=u<=c:side='bottom';pitch=c-a
        elif abs(dy)<=1 and dx<=-3 and abs(u-a)<=1 and b<=v<=d:side='left';pitch=d-b
        elif abs(dy)<=1 and dx>=3 and abs(u-c)<=1 and b<=v<=d:side='right';pitch=d-b
        else:return []
        if not 8<=pitch<=64:return []
        result.append(dict(member=item['designator']+'.'+key,point=list(point),side=side,pitch=pitch))
    if {r['side'] for r in result} not in ({'top','bottom'},{'left','right'}):return []
    return result


def review_traced_wire_labels(rgb,detections,texts,recognize,*,max_terminals=128):
    """Literal logical-label proposals attached to measured terminal routes."""
    from .power import _red_mask
    from .partial_pin_review import lead_slots
    from .single_terminal_frames import single_terminal_body_regions
    from .green_wire_layer import green_wire_mask
    from .pixel_wire_trace import skeletonize
    if type(max_terminals) is not int or not 1<=max_terminals<=128:raise ValueError('Bounded label terminal inventory required')
    report=dict(groups={},observations=[],rejected=[],views=0,network_mutated=False,
                agreement_is_not_independent=True)
    if rgb.shape[0]*rgb.shape[1]>16_000_000:return dict(report,reason='pixel_budget')
    red=_red_mask(rgb);terminals=[]
    for item in detections:
        kind=item.get('type')
        if kind=='pin':
            if not single_terminal_body_regions([item]):continue
        elif kind=='box':
            if not (item.get('closed_frame_evidence') or item.get('achromatic_ic_evidence')):continue
        else:
            terminals.extend(committed_passive_terminals(item))
            continue
        slots=lead_slots(item,red,require_complete=True)
        for pin in item.get('pins',[]):
            matches=[s for s in slots if math.dist(s['point'],pin['point'])<=2]
            if len(matches)!=1:continue
            slot=matches[0];axis=1 if slot['side'] in ('left','right') else 0
            gaps=[abs(s['point'][axis]-slot['point'][axis]) for s in slots if s['side']==slot['side']
                  and 8<=abs(s['point'][axis]-slot['point'][axis])<=64]
            a,b,c,d=item['bbox'];pitch=min(gaps) if gaps else d-b if axis==1 else c-a
            if not 8<=pitch<=64:continue
            terminals.append(dict(member=item['designator']+'.'+str(pin['number']),
                                  point=list(pin['point']),side=slot['side'],pitch=pitch))
    counts=Counter(t['member'] for t in terminals)
    terminals=[t for t in terminals if counts[t['member']]==1]
    if len(terminals)>max_terminals:return dict(report,reason='terminal_budget')
    if not callable(recognize):return dict(report,reason='no_reader')
    try:
        raw,_=green_wire_mask(rgb);skeleton=skeletonize(raw);rows=[];jobs=[]
        for terminal in terminals:
            for trace in trace_label_routes(skeleton,raw,terminal['point'],terminal['side']):
                if trace['reason'] not in ('endpoint','unresolved_junction','terminal'):continue
                view=label_views(rgb,trace['path'],terminal['pitch'])
                if view is None and trace['reason']=='endpoint':
                    choices=[label_views(rgb,trace['path'],terminal['pitch'],label_hint=t) for t in texts]
                    choices=[v for v in choices if v is not None]
                    if len(choices)==1:view=choices[0]
                if view is None:continue
                rows.append(dict(terminal,bbox=view['bbox'],path=trace['path'],crossings=trace['crossings'],
                                 trace_reason=trace['reason'],branch_proof=trace.get('branch_proof')))
                jobs.extend(view['views'])
        if len(jobs)>512:return dict(report,reason='label_view_budget')
        readings=[]
        for start in range(0,len(jobs),320):
            batch=recognize(jobs[start:start+320]);report['views']+=len(jobs[start:start+320])
            if not isinstance(batch,list) or len(batch)!=len(jobs[start:start+320]):raise ValueError('Label reading count mismatch')
            readings.extend(batch)
        for index,row in enumerate(rows):
            pair=readings[2*index:2*index+2];label=literal_label(pair)
            eligible=label if label and re.fullmatch(r'[A-Za-z][A-Za-z0-9_+./-]{2,39}',label) else None
            report['observations'].append(dict(row,readings=pair,eligible_label=eligible))
        report['groups'],report['conflicted_members']=group_literal_observations(report['observations'])
        return dict(report,reason='ok')
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError) as exc:
        return dict(report,reason='review_failed',error_type=type(exc).__name__,groups={})
