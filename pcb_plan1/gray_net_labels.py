"""Experimental enclosed achromatic label evidence; does not connect networks."""
import cv2
import numpy as np
import re
import math
import collections


def valid_label(token):
    return isinstance(token, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_+./-]{0,39}', token) is not None


def eligible_label_valid(row):
    token=row.get('eligible_label')
    if valid_label(token):return True
    if row.get('overline_evidence') is not True or not isinstance(token,str):return False
    match=re.fullmatch(r'([A-Za-z0-9_+./-]*)~\{([A-Za-z0-9][A-Za-z0-9_+./-]*)\}',token)
    return bool(match and valid_label(match[1]+match[2]))


def detached_overbar(patch):
    """A separate short horizontal component above whole letter components."""
    pixels=patch.astype(np.int16)
    ink=(pixels.max(2)-pixels.min(2)<=25)&(pixels.max(2)<225)
    _,_,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    maximum_height=max((s[3] for s in stats[1:]),default=0)
    letters=[s for s in stats[1:] if s[3]>=max(4,maximum_height/2) and s[4]>=3]
    if not letters:return False
    x1=min(s[0] for s in letters);x2=max(s[0]+s[2] for s in letters)
    top=min(s[1] for s in letters);font=float(np.median([s[3] for s in letters]))
    width=x2-x1;margin=max(1,math.ceil(font/2));bars=[]
    for x,y,w,h,area in stats[1:]:
        if (y+h<top and h<=max(2,font/3) and w>=max(4,.75*width)
                and x>=x1-margin and x+w<=x2+margin and area>=.75*w*h):
            bars.append((x,y,w,h))
    return len(bars)==1


def independent_word_patch(rgb,row):
    """Keep raw gray components separated from the closed frame component."""
    a,b,c,d=row['bbox'];raw=rgb[b:d,a:c]
    pixels=raw.astype(np.int16)
    ink=(pixels.max(2)-pixels.min(2)<=25)&(pixels.max(2)<225)
    _,labels,_,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    boundary=set(map(int,np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]]))
    keep=ink&~np.isin(labels,list(boundary))
    patch=np.full_like(raw,255);patch[keep]=raw[keep]
    return patch


def observed_port_proposals(rows):
    """Only confirmed words inside measured arrow faces may become ports."""
    from .amber_port_shapes import classify_port_polygon
    proposals=[]
    for row in rows:
        name=row.get('eligible_label');outline=row.get('outline_polygon')
        if not eligible_label_valid(row) or not outline:continue
        literal=row.get('literal_label',name)
        readings=row.get('readings',[])
        if len(readings)!=2 or not all(
                r.get('text')==literal and type(r.get('score')) in (int,float)
                and math.isfinite(r['score']) and .9<=r['score']<=1 for r in readings):continue
        contour=np.array(outline,np.int32).reshape(-1,1,2)
        polygon=cv2.approxPolyDP(cv2.convexHull(contour),.035*cv2.arcLength(contour,True),True).reshape(-1,2)
        shape=classify_port_polygon(polygon,row['contact']['side'])
        if shape['type'] is None:continue
        a,b,c,d=row['bbox'];x,y=row['contact']['point']
        proposals.append(dict(label=name,literal_label=literal,semantic_changes=row.get('semantic_changes',[]),
            type=shape['type'],contact=row['contact'],glyph_bbox=row['bbox'],
            bbox=[min(a,int(np.floor(x))),min(b,int(np.floor(y))),
                  max(c,int(np.ceil(x))+1),max(d,int(np.ceil(y))+1)],
            readings=row['readings'],source='measured_gray_outline',shape=shape))
    return dict(proposals=proposals,candidates=len(rows),budget_exceeded=False)


def interior_patch(rgb, candidate):
    a, b, c, d = candidate['bbox']
    patch = rgb[b:d, a:c].copy()
    polygon = np.asarray(candidate['outline_polygon'], dtype=np.int32)-[a, b]
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, polygon.astype(np.int32), 255)
    # Padding keeps distance-to-boundary defined even for rectangular outlines.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    patch[distance <= 2] = 255
    return patch


def read_labels(rgb, texts, recognize, max_candidates=128, *, measured_contacts=False,
                semantic_identifiers=False):
    if type(semantic_identifiers) is not bool:
        raise ValueError('Gray identifier semantics require boolean opt-in')
    rows = candidates(rgb, texts, allow_unread=True,measured_contacts=measured_contacts)
    if len(rows) > max_candidates:
        raise ValueError('Gray label recognition budget exceeded')
    jobs = []
    for row in rows:
        patch = interior_patch(rgb, row)
        patch = cv2.copyMakeBorder(patch, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for method in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
            jobs.append(cv2.resize(patch, None, fx=3, fy=3, interpolation=method))
    readings = recognize(jobs) if jobs else []
    if len(readings) != len(jobs):
        raise ValueError('Gray label recognition count mismatch')
    for index, row in enumerate(rows):
        first, second = readings[2*index:2*index+2]
        row['readings'] = [first, second]
        token = first.get('text')
        row['eligible_label'] = token if (token == second.get('text') and valid_label(token) and
            min(first.get('score', 0), second.get('score', 0)) >= .9) else None
        if (measured_contacts or semantic_identifiers) and row['eligible_label'] is not None:
            row['literal_label']=token
            if semantic_identifiers:
                from .identifier_semantics import resolve_identifier
                row['eligible_label'],row['semantic_changes']=resolve_identifier(token)
            row['overline_evidence']=detached_overbar(independent_word_patch(rgb,row))
            if row['overline_evidence']:row['eligible_label']='~{'+row['eligible_label']+'}'
    if measured_contacts or semantic_identifiers:
        references={}
        def confirmed(row):
            token=row.get('literal_label');readings=row.get('readings',[])
            return (valid_label(token) and len(readings)==2 and all(
                r.get('text')==token and type(r.get('score')) in (int,float)
                and math.isfinite(r['score']) and .9<=r['score']<=1 for r in readings))
        for row in rows:
            if row.get('overline_evidence') is True and confirmed(row):
                references.setdefault(row['literal_label'],[]).append(row)
        for row in rows:
            if row.get('overline_evidence') or not row.get('eligible_label') or not confirmed(row):continue
            patch=independent_word_patch(rgb,row)
            for reference in references.get(row['literal_label'],[]):
                if reference['bbox']==row['bbox']:continue
                proof=_matched_literal_bar(patch,independent_word_patch(rgb,reference))
                if proof is None:continue
                row['overline_evidence']=True
                row['overline_reference_evidence']=dict(reference_bbox=reference['bbox'],literal_label=row['literal_label'],proof=proof)
                row['eligible_label']='~{'+row['eligible_label']+'}'
                break
        partial_jobs=[];partial_rows=[]
        for row in rows:
            if row.get('overline_evidence') or not row.get('eligible_label') or not confirmed(row):continue
            patch=independent_word_patch(rgb,row);proof=_partial_suffix_proposal(patch)
            if proof is None:continue
            a,b,c,d=proof.get('glyph_bbox',proof['bbox']);crop=patch[b:d,a:c]
            crop=cv2.copyMakeBorder(crop,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
            partial_jobs.extend(cv2.resize(crop,None,fx=3,fy=3,interpolation=method) for method in (cv2.INTER_CUBIC,cv2.INTER_NEAREST))
            row['partial_overline_geometry']=proof
            row['eligible_label_before_partial']=row['eligible_label'];row['eligible_label']=None
            partial_rows.append(row)
        if partial_jobs:
            try:
                extra=recognize(partial_jobs)
                if len(extra)!=len(partial_jobs):raise ValueError('Partial overbar recognition count mismatch')
                for index,row in enumerate(partial_rows):
                    readings=extra[2*index:2*index+2];row['partial_overline_readings']=readings
                    token=readings[0].get('text');literal=row['literal_label'];canonical=row['eligible_label_before_partial']
                    if not (valid_label(token) and 0<len(token)<len(literal) and literal.endswith(token) and canonical.endswith(token) and all(
                            r.get('text')==token and type(r.get('score')) in (int,float) and math.isfinite(r['score']) and 0<=r['score']<=1 for r in readings) and any(r['score']>=.9 for r in readings)):continue
                    prefix=canonical[:-len(token)]
                    row['eligible_label']=prefix+'~{'+token+'}'
                    row['overline_evidence']=True
                    row['overline_span_evidence']=dict(start=len(prefix),stop=len(canonical),literal_suffix=token,geometry=row['partial_overline_geometry'],readings=readings,evidence_policy='two_strong_full_word_views_plus_one_strong_owned_suffix_view_with_no_literal_disagreement')
            except (ValueError,TypeError,KeyError,RuntimeError) as error:
                for row in partial_rows:
                    row['eligible_label']=None;row['partial_overline_warning']=type(error).__name__
    return rows


def candidates(rgb, texts, *, trace=None, allow_unread=False,measured_contacts=False):
    if type(measured_contacts) is not bool:
        raise ValueError('Measured gray contacts require boolean opt-in')
    if trace is not None and not isinstance(trace, dict):
        raise ValueError('Gray label trace must be a dictionary')
    decisions = []
    pixels = rgb.astype(np.int16)
    gray = ((pixels.max(axis=2)-pixels.min(axis=2) <= 25) & (pixels.max(axis=2) < 225))
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+15))
    contours, hierarchy = cv2.findContours(gray.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    if hierarchy is None:
        if trace is not None:
            trace.update(decisions=[], result=[])
        return output
    for index, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if not (20 <= w <= 180 and 8 <= h <= 45 and 2 <= w/h <= 14 and area >= .6*w*h):
            if trace is not None and w >= 20 and h >= 8:
                decisions.append(dict(bbox=[x, y, x+w, y+h], reason='geometry_filter', area=area))
            continue
        if hierarchy[0][index][2] < 0:
            continue
        polygon = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if len(polygon) < 4 or hull_area <= 0 or area/hull_area < .9:
            if trace is not None:
                decisions.append(dict(bbox=[x, y, x+w, y+h], reason='polygon_filter',
                                      vertices=len(polygon), convex_fill=area/hull_area if hull_area else 0))
            continue
        matches = []
        for text in texts:
            a, b, c, d = text['bbox']
            centre = ((a+c)/2, (b+d)/2)
            if text.get('score', 0) >= .8 and cv2.pointPolygonTest(contour, centre, False) >= 0:
                matches.append(text)
        if len(matches) != 1 and not (allow_unread and not matches):
            if trace is not None:
                decisions.append(dict(bbox=[x, y, x+w, y+h],
                    reason='missing_or_ambiguous_text', matched_texts=[t['text'] for t in matches]))
            continue
        raw_text = matches[0]['text'] if matches else None
        score = matches[0]['score'] if matches else 0.0
        contacts = []
        cy = y+(h-1)/2
        for side, edge, direction in (('left', x, -1), ('right', x+w-1, 1)):
            rows = []
            ends=[]
            for yy in range(max(0, round(cy)-2), min(green.shape[0], round(cy)+3)):
                if measured_contacts:
                    # RETR_TREE can return the inner face of several touching
                    # label outlines. Follow its actual gray stroke to green;
                    # never bridge whitespace or assume a fixed border pad.
                    xx=edge;steps=0
                    while 0<=xx<green.shape[1] and gray[yy,xx] and steps<=h/2:
                        xx+=direction;steps+=1
                    if (not steps or steps>h/2 or not all(
                            0<=xx+direction*i<green.shape[1] and green[yy,xx+direction*i]
                            for i in range(5))):continue
                    rows.append(yy);ends.append(xx-direction)
                    continue
                xs = [edge+direction*i for i in range(1, 6)]
                if all(0 <= xx < green.shape[1] and green[yy, xx] for xx in xs):
                    rows.append(yy)
            if rows:
                contacts.append(dict(side=side, point=[float(np.median(ends)) if measured_contacts else edge,
                                                       float(np.median(rows))]))
        if len(contacts) == 1:
            output.append(dict(bbox=[x, y, x+w, y+h], raw_text=raw_text,
                               score=score, contact=contacts[0],
                               outline_polygon=cv2.convexHull(contour).reshape(-1, 2).tolist()))
        if trace is not None:
            decisions.append(dict(bbox=[x, y, x+w, y+h], raw_text=raw_text,
                reason='accepted_before_deduplication' if len(contacts) == 1 else 'missing_or_ambiguous_contact',
                contacts=contacts))
    kept = []
    for candidate in sorted(output, key=lambda row: -(row['bbox'][2]-row['bbox'][0])*(row['bbox'][3]-row['bbox'][1])):
        a, b, c, d = candidate['bbox']
        duplicate = False
        for old in kept:
            x, y, z, w = old['bbox']
            intersection = max(0, min(c, z)-max(a, x))*max(0, min(d, w)-max(b, y))
            union = (c-a)*(d-b)+(z-x)*(w-y)-intersection
            if (candidate['raw_text'] == old['raw_text'] and
                    candidate['contact']['side'] == old['contact']['side'] and
                    union > 0 and intersection/union > .6):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    result = sorted(kept, key=lambda row: (row['bbox'][1], row['bbox'][0]))
    if trace is not None:
        trace.update(decisions=decisions, result=result)
    return result


def _attached_bar_proposal(patch):
 p=patch.astype(np.int16);ink=(p.max(2)-p.min(2)<=25)&(p.max(2)<225);yy,xx=np.nonzero(ink)
 if not len(xx):return None
 left,right,top,bottom=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1
 width=right-left;height=bottom-top
 if height<6 or width<8:return None
 bands=[]
 for y in range(top,min(bottom,top+max(2,height//3))):
  row=ink[y];padded=np.pad(row.astype(np.int8),(1,1));starts=np.flatnonzero(np.diff(padded)==1);ends=np.flatnonzero(np.diff(padded)==-1)
  for a,b in zip(starts,ends):
   if b-a>=max(4,.75*width):bands.append((y,int(a),int(b)))
 if not bands:return None
 y,a,b=bands[0];ys={z for z,_,_ in bands};end=y+1
 while end in ys:end+=1
 if end-y>max(2,height/3):return None
 below=ink.copy();below[:min(bottom,end+1)]=False
 _,_,stats,_=cv2.connectedComponentsWithStats(below.astype(np.uint8),8)
 letters=[s for s in stats[1:] if s[3]>=max(4,height/2) and s[4]>=3]
 complex_letters=[s for s in letters if s[2]>=s[3]/3]
 if len(complex_letters)<2:return None
 x1=min(s[0] for s in letters);x2=max(s[0]+s[2] for s in letters);font=float(np.median([s[3] for s in letters]));margin=max(1,math.ceil(font/2))
 if a<x1-margin or b>x2+margin or b-a<.75*(x2-x1):return None
 return {'bar':[a,y,b,end],'remaining_glyphs':len(letters),'remaining_complex_glyphs':len(complex_letters),'pixels_changed_in_source':False}

def _bar_ink(patch):
 p=patch.astype(np.int16);return (p.max(2)-p.min(2)<=25)&(p.max(2)<225)

def _ink_bounds(ink):
 yy,xx=np.nonzero(ink)
 return None if not len(xx) else [int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1]

def _detached_reference_glyphs(patch):
 if not detached_overbar(patch):return None
 ink=_bar_ink(patch);_,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8);maximum=max((s[3] for s in stats[1:]),default=0);letters=[s for s in stats[1:] if s[3]>=max(4,maximum/2) and s[4]>=3]
 if not letters:return None
 left=min(s[0] for s in letters);right=max(s[0]+s[2] for s in letters);top=min(s[1] for s in letters);font=float(np.median([s[3] for s in letters]));margin=max(1,math.ceil(font/2));bars=[i for i,(x,y,w,h,area) in enumerate(stats) if i and y+h<top and h<=max(2,font/3) and w>=max(4,.75*(right-left)) and x>=left-margin and x+w<=right+margin and area>=.75*w*h]
 if len(bars)!=1:return None
 glyph=ink&(labels!=bars[0]);bounds=_ink_bounds(glyph)
 if bounds is None:return None
 a,b,c,d=bounds;return glyph[b:d,a:c]

def _matched_literal_bar(query,reference):
 ref=_detached_reference_glyphs(reference);proposal=_attached_bar_proposal(query)
 if ref is None or proposal is None:return None
 ink=_bar_ink(query);a,y,b,end=proposal['bar'];glyph=ink.copy();glyph[y:end,a:b]=False;bounds=_ink_bounds(glyph)
 if bounds is None:return None
 x1,y1,x2,y2=bounds;q=glyph[y1:y2,x1:x2]
 # A natural letter cap cannot be deleted and then treated as extra ink:
 # its retained body would be shorter than the independently observed word.
 if end>y1 or q.shape[0]!=ref.shape[0] or abs(q.shape[1]-ref.shape[1])>1:return None
 width=max(q.shape[1],ref.shape[1]);q=np.pad(q,((0,0),(0,width-q.shape[1])));r=np.pad(ref,((0,0),(0,width-ref.shape[1])));kernel=np.ones((3,3),np.uint8);qd=cv2.dilate(q.astype(np.uint8),kernel)>0;rd=cv2.dilate(r.astype(np.uint8),kernel)>0
 qscore=float((q&rd).sum()/q.sum());rscore=float((r&qd).sum()/r.sum())
 if min(qscore,rscore)<.9:return None
 return {'bar':proposal['bar'],'query_body_height':int(q.shape[0]),'reference_body_height':int(ref.shape[0]),'query_glyph_support':qscore,'reference_glyph_support':rscore,'reference_kind':'same_image_same_literal_detached_bar'}


def _partial_suffix_proposal(patch):
 p=patch.astype(np.int16);ink=(p.max(2)-p.min(2)<=25)&(p.max(2)<225);count,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8);yy,xx=np.nonzero(ink)
 if not len(xx):return None
 modes=collections.Counter((int(s[3]),int(s[1]+s[3])) for s in stats[1:] if s[3]>=4 and s[4]>=3)
 if not modes:return None
 ranked=modes.most_common()
 if ranked[0][1]<2 or len(ranked)>1 and ranked[0][1]==ranked[1][1]:return None
 (font,bottom),support=ranked[0];top=bottom-font;wordleft=int(xx.min());wordright=int(xx.max())+1;found={}
 for y in range(max(0,top-max(2,font//3)),top):
  row=np.pad(ink[y].astype(np.int8),(1,1));starts=np.flatnonzero(np.diff(row)==1);ends=np.flatnonzero(np.diff(row)==-1)
  for a,b in zip(starts,ends):
   if not max(4,font)<=b-a<.75*(wordright-wordleft):continue
   label=int(labels[y,(a+b)//2]);cx,cy,cw,ch,area=map(int,stats[label])
   if cx<=wordleft or cx+cw!=wordright or cx<a-1 or cx+cw>b+1 or cy+ch!=bottom:continue
   body=(labels==label);body[:top]=False;by,bx=np.nonzero(body)
   if not len(bx) or int(by.min())!=top or int(by.max())+1!=bottom:continue
   if set(np.unique(labels[cy:cy+ch,cx:cx+cw]))-{0,label}:continue
   found[label]={'bbox':[cx,cy,cx+cw,cy+ch],'font_top':top,'font_height':font,'font_peer_count':support,'source_component_area':area,'suffix_geometry_only':True}
 # A suffix bar may be a separate component rather than joined to its letters.
 # Use complete same-font glyphs under the measured bar; the prefix supplies
 # independent height/baseline evidence and is never inferred from a net name.
 margin=max(1,math.ceil(font/3))
 for label in range(1,count):
  a,y,w,h,area=map(int,stats[label]);b=a+w
  if not (max(4,font)<=w<.75*(wordright-wordleft) and y+h<top
          and 0<top-(y+h)<=max(2,font//3) and h<=max(2,font/3)
          and area>=.75*w*h and a>wordleft):continue
  suffix=[i for i in range(1,count) if int(stats[i][1])==top
          and int(stats[i][3])==font and int(stats[i][4])>=3
          and int(stats[i][0])>=a-margin and int(stats[i][0]+stats[i][2])<=b+margin]
  if not suffix:continue
  left=min(int(stats[i][0]) for i in suffix)
  right=max(int(stats[i][0]+stats[i][2]) for i in suffix)
  prefix=[i for i in range(1,count) if int(stats[i][1])==top
          and int(stats[i][3])==font and int(stats[i][4])>=3
          and int(stats[i][0]+stats[i][2])<left]
  if (right!=wordright or len(prefix)<2 or w<.75*(right-left)
          or abs(a-left)>margin or abs(b-right)>margin):continue
  bounds=[min(a,left),y,max(b,right),bottom]
  x1,y1,x2,y2=bounds
  if set(map(int,np.unique(labels[y1:y2,x1:x2])))-{0,label,*suffix}:continue
  found[label]={'bbox':bounds,'font_top':top,'font_height':font,
      'font_peer_count':len(prefix),'source_component_area':int(area+sum(stats[i][4] for i in suffix)),
      'suffix_geometry_only':True,'bar_kind':'detached_suffix','bar_bbox':[a,y,b,y+h],
      'complete_suffix_components':len(suffix),'glyph_bbox':[left,top,right,bottom]}
 return next(iter(found.values())) if len(found)==1 else None
