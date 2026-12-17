"""Joint local words owned by observed horizontal leads; no package inference."""
import copy
import math
from collections import Counter

import cv2
import numpy as np

from .power import _red_mask
from .visible_ic_pins import LABEL, NUMBER, _horizontal_leads, _overlined_name


def _terminal_nc_ink(rgb, points):
    """Only a compact blue X centered on one observed terminal is marker ink."""
    pixels=np.asarray(rgb).astype(np.int16)
    blue=((pixels[:,:,2]>pixels[:,:,0]+25)&(pixels[:,:,2]>pixels[:,:,1]+25)
          &(pixels.max(2)<225))
    _,labels,stats,centres=cv2.connectedComponentsWithStats(blue.astype(np.uint8),8)
    result=np.zeros(blue.shape,np.bool_)
    for index,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (7<=w<=19 and 7<=h<=19 and .6<=w/h<=1.6):continue
        centre=centres[index]
        if sum(math.dist(centre,p)<=2.5 for p in points)!=1:continue
        cx,cy=map(round,centre);radius=min(w,h)//2
        def hit(dx,dy,spread=1):
            xx,yy=cx+dx,cy+dy
            return bool(np.any(labels[max(0,yy-spread):yy+spread+1,
                                      max(0,xx-spread):xx+spread+1]==index))
        steps=range(3,radius+1)
        diagonal=[hit(dx*r,dy*r) for r in steps for dx,dy in ((1,1),(1,-1),(-1,1),(-1,-1))]
        axial=[hit(dx*r,dy*r,spread=0) for r in steps for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))]
        if diagonal and sum(diagonal)>=.8*len(diagonal) and sum(axial)<=.25*len(axial):
            result|=labels==index
    return result


def word_views(rgb, bounds, *, near_edge=None, owned_ink=None):
    left, top, right, bottom = bounds
    if not 0 <= left < right <= rgb.shape[1] or not 0 <= top < bottom <= rgb.shape[0]:
        return None
    crop = rgb[top:bottom, left:right]
    pixels = crop.astype(np.int16)
    green_wire = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    ink = (pixels.max(axis=2) < 225) & ~green_wire
    if owned_ink is not None:
        if owned_ink.shape != ink.shape or owned_ink.dtype != np.bool_:
            raise ValueError('Owned word pixels must be a crop-shaped boolean mask')
        ink &= owned_ink
    if near_edge is not None:
        if near_edge not in ('left', 'right'):
            raise ValueError('Word owner must be a horizontal body edge')
        columns = np.flatnonzero(ink.any(axis=0))
        if not len(columns):
            return None
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype('uint8'), 8)
        heights = [height for _, _, _, height, area in stats[1:] if height >= 4 and area >= 3]
        separation = float(np.median(heights)) if heights else ink.shape[0]
        # Whitespace wider than a measured character separates inner annotations.
        groups = np.split(columns, np.flatnonzero(np.diff(columns) > separation)+1)
        selected = groups[0] if near_edge == 'left' else groups[-1]
        ink[:, :selected[0]] = False
        ink[:, selected[-1]+1:] = False
    yy, xx = np.nonzero(ink)
    if len(xx) < 3 or yy.max()-yy.min() < 4:
        return None
    # A clipped glyph cannot be repaired by OCR consensus.
    if xx.min() == 0 or yy.min() == 0 or xx.max() == ink.shape[1]-1 or yy.max() == ink.shape[0]-1:
        return None
    x1, y1, x2, y2 = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
    keep = ink[y1:y2, x1:x2]
    color = np.full((y2-y1, x2-x1, 3), 255, np.uint8)
    color[keep] = crop[y1:y2, x1:x2][keep]
    mono = np.full_like(color, 255)
    mono[keep] = 0
    views = [cv2.resize(cv2.copyMakeBorder(v, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                         value=(255, 255, 255)), None, fx=4, fy=4,
                        interpolation=cv2.INTER_CUBIC) for v in (color, mono)]
    return dict(views=views, bounds=list(bounds),
                glyph_bounds=[left+x1, top+y1, left+x2, top+y2])


def _measured_row_views(item, rgb, red, banks, levels, pitch):
    """Whole raw glyph components, excluding only proven frame/lead strokes."""
    from .measured_green_junctions import normal_stroke_width
    a,b,c,d=item['bbox'];height,width=red.shape
    xs=[x for bank in banks.values() for x,_ in bank]
    left=max(0,math.floor(min([a-60,*xs]))-12)
    right=min(width,math.ceil(max([c+60,*xs]))+13)
    top=max(0,math.floor(b)-12);bottom=min(height,math.ceil(d)+13)
    pixels=rgb[top:bottom,left:right].astype(np.int16)
    local_red=red[top:bottom,left:right]
    profiles=[]
    for horizontal,face,start,end,extent,origin in (
            (False,a,b+2,d-1,width,left),(False,c,b+2,d-1,width,left),
            (True,b,a+2,c-1,height,top),(True,d,a+2,c-1,height,top)):
        positions=[];middle=round(face)
        for cross in range(max(0,middle-12),min(extent,middle+13)):
            sample=(red[cross,math.ceil(start):math.floor(end)] if horizontal else
                    red[math.ceil(start):math.floor(end),cross])
            if sample.size and float(sample.mean())>=.85:positions.append(cross)
        groups=[]
        for value in positions:
            if groups and value==groups[-1][-1]+1:groups[-1].append(value)
            else:groups.append([value])
        choices=[group for group in groups if min(abs(x-face) for x in group)<=2]
        if len(choices)!=1 or len(choices[0])>12:return None
        band=choices[0]
        if band[0]<=max(0,middle-12) or band[-1]>=min(extent-1,middle+12):return None
        profiles.append((band[0]-origin,band[-1]-origin))
    lo,hi,up,down=profiles
    structure=np.zeros(local_red.shape,np.bool_)
    structure[up[0]:down[1]+1,lo[0]:lo[1]+1]=True
    structure[up[0]:down[1]+1,hi[0]:hi[1]+1]=True
    structure[up[0]:up[1]+1,lo[0]:hi[1]+1]=True
    structure[down[0]:down[1]+1,lo[0]:hi[1]+1]=True
    for side,bank in banks.items():
        face=a if side=='left' else c
        for x,y in bank:
            run=dict(a=min(x,face),b=max(x,face),fixed=y,thickness=1)
            stroke=normal_stroke_width(red,run,True)
            if not 1<=stroke<=12:return None
            y1=math.ceil(y-(stroke-1)/2)-top;y2=math.floor(y+(stroke-1)/2)-top+1
            x1=math.floor(min(x,face))-left;x2=math.ceil(max(x,face))-left+1
            structure[max(0,y1):y2,max(0,x1):x2]=True
    structure &= local_red
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    marker_ink=_terminal_nc_ink(rgb[top:bottom,left:right],
        [[x-left,y-top] for bank in banks.values() for x,y in bank])
    ink=(pixels.max(axis=2)<225)&~green&~structure&~marker_ink
    count,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
    if count>8192:return None
    inner=(lo[1]+1,up[1]+1,hi[0],down[0])
    glyphs=[];residuals=[]
    adjacent=cv2.dilate(structure.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    for number,(x,y,w,h,area) in enumerate(stats[1:],1):
        if x==0 or y==0 or x+w==ink.shape[1] or y+h==ink.shape[0]:continue
        row=dict(id=number,x=int(x),y=int(y),w=int(w),h=int(h),area=int(area))
        glyphs.append(row)
        inside=(inner[0]<=x and x+w<=inner[2] and inner[1]<=y and y+h<=inner[3])
        if inside and h>=4 and area>=3 and h<=1.5*pitch:
            cy=top+y+h/2
            residuals.append(cy-min(levels,key=lambda q:abs(cy-q)))
    if len(residuals)<3:return None
    offset=float(np.median(residuals))
    if abs(offset)>=pitch/2:return None
    owned={index:[] for index in range(len(levels))};blocked=set()
    for glyph in glyphs:
        x,y,w,h=(glyph[k] for k in ('x','y','w','h'))
        inside=(inner[0]<=x and x+w<=inner[2] and inner[1]<=y and y+h<=inner[3])
        overlaps=(x<inner[2] and x+w>inner[0] and y<inner[3] and y+h>inner[1])
        cy=top+y+h/2
        choices=sorted((abs(cy-(value+offset)),index) for index,value in enumerate(levels))
        if not overlaps or choices[0][0]>pitch/2:continue
        index=choices[0][1]
        if not inside or h>1.5*pitch or (len(choices)>1 and choices[1][0]-choices[0][0]<=2):
            blocked.add(index);continue
        selected=labels[y:y+h,x:x+w]==glyph['id']
        if np.any(selected&local_red[y:y+h,x:x+w]&adjacent[y:y+h,x:x+w]):
            blocked.add(index);continue
        owned[index].append(glyph)

    def views(glyphs,side=None):
        if not glyphs:return None
        x1=max(0,min(g['x'] for g in glyphs)-2);x2=min(ink.shape[1],max(g['x']+g['w'] for g in glyphs)+2)
        y1=max(0,min(g['y'] for g in glyphs)-2);y2=min(ink.shape[0],max(g['y']+g['h'] for g in glyphs)+2)
        mask=np.isin(labels[y1:y2,x1:x2],[g['id'] for g in glyphs])
        return word_views(rgb,[left+x1,top+y1,left+x2,top+y2],near_edge=side,owned_ink=mask)

    result={}
    for side,bank in banks.items():
        for x,y in bank:
            index=min(range(len(levels)),key=lambda n:abs(y-levels[n]))
            name=views(owned[index],side) if index not in blocked else None
            candidates=[]
            for glyph in glyphs:
                gx,gy,gw,gh=(glyph[k] for k in ('x','y','w','h'))
                outside=(gx+gw<=lo[0] if side=='left' else gx>=hi[1]+1)
                centre=left+gx+gw/2;face=a if side=='left' else c
                if not outside or not (face-60<=centre<=face+2 if side=='left' else face-2<=centre<=face+60):continue
                baseline=top+gy+gh
                distances=sorted((abs(baseline-q),q) for _,q in bank)
                # A complete digit belongs to the nearest measured terminal row.
                # Font height does not determine its distance above the lead.
                if (distances[0][1]!=y or distances[0][0]>=pitch/2 or
                        len(distances)>1 and distances[1][0]-distances[0][0]<=2):continue
                selected=labels[gy:gy+gh,gx:gx+gw]==glyph['id']
                if np.any(selected&local_red[gy:gy+gh,gx:gx+gw]&adjacent[gy:gy+gh,gx:gx+gw]):continue
                candidates.append(glyph)
            result[side,x,y]=dict(name=name,number=views(candidates))
    return result


def observations(item, rgb, *, observed_slots=None, measured_rows=False):
    if type(measured_rows) is not bool:
        raise ValueError('Measured word rows require boolean opt-in')
    red = _red_mask(rgb)
    a, b, c, d = item['bbox']
    rows, rejected = [], []
    banks = {side: (_horizontal_leads(red, item['bbox'], side, require_complete=True)
                   if observed_slots is None else observed_slots[side])
             for side in ('left', 'right')}
    shared_pitch = None
    if measured_rows:
        levels = []
        for y in sorted(y for bank in banks.values() for _, y in bank):
            if not levels or y-levels[-1] > 2:
                levels.append(y)
        gaps = [y-x for x, y in zip(levels, levels[1:])]
        if len(gaps) >= 2 and min(gaps) >= 8:
            # Raster rounding alternates adjacent spacings. Estimate one grid
            # from all observed lead centres instead of accumulating the
            # smallest rounded gap across a tall body.
            indices = np.r_[0, np.cumsum([round(g/min(gaps)) for g in gaps])]
            pitch, origin = np.linalg.lstsq(
                np.column_stack((indices, np.ones(len(indices)))), levels, rcond=None)[0]
            if pitch >= 8 and np.max(np.abs(np.array(levels)-(origin+pitch*indices))) <= 2:
                shared_pitch = pitch
        if shared_pitch is None:
            # An irregular or unresolved grid cannot authorize new word crops.
            return observations(item, rgb, observed_slots=observed_slots)
    measured=None
    if measured_rows:
        measured=_measured_row_views(item,rgb,red,banks,levels,shared_pitch)
        if measured is None:return observations(item,rgb,observed_slots=observed_slots)
    for side in ('left', 'right'):
        leads = banks[side]
        gaps = [abs(y-q) for _, y in leads for _, q in leads if abs(y-q) > 2]
        if shared_pitch is None and (not gaps or min(gaps) < 8):
            continue
        pitch = shared_pitch if shared_pitch is not None else min(gaps)
        edge = a if side == 'left' else c
        for x, y in leads:
            # A digit can extend beside the observed terminal; never cut at the terminal itself.
            number_bounds = [math.floor(x)-3 if side == 'left' else math.ceil(edge)+2,
                             math.floor(y-.85*pitch),
                             math.floor(edge)-2 if side == 'left' else math.ceil(x)+4, math.floor(y)]
            name_bounds = [math.ceil(a)+3 if side == 'left' else math.ceil((a+c)/2)+2,
                           math.floor(y-.5*pitch)+1,
                           math.floor((a+c)/2)-2 if side == 'left' else math.floor(c)-3,
                           math.ceil(y+.5*pitch)]
            legacy_name_bounds = name_bounds.copy()
            if measured_rows:
                # A literal word can cross the body's centre. Visible whitespace
                # chooses the edge-owned glyph group instead of a half-box cut.
                name_bounds[0], name_bounds[2] = math.ceil(a)+3, math.floor(c)-3
            if measured is None:
                number = word_views(rgb, number_bounds)
                name = word_views(rgb, name_bounds, near_edge=side)
            else:
                # Retain independently complete original views. Expanded
                # component selection is needed only for clipped/missing words;
                # including extra anti-aliased lead fragments degrades OCR.
                number=(word_views(rgb,number_bounds) or measured[side,x,y]['number'])
                name=(word_views(rgb,legacy_name_bounds,near_edge=side)
                      or measured[side,x,y]['name'])
            if number is None or name is None:
                rejected.append(dict(point=[x, y], reason='missing_or_clipped_local_words',
                                     number_bounds=number_bounds, name_bounds=name_bounds,
                                     number_complete=number is not None, name_complete=name is not None))
                continue
            rows.append(dict(point=[x, y], side=side, number=number, name=name))
    if measured_rows:
        claims = Counter(tuple(row['name']['glyph_bounds']) for row in rows)
        unique = []
        for row in rows:
            if claims[tuple(row['name']['glyph_bounds'])] != 1:
                rejected.append(dict(point=row['point'],reason='shared_name_glyph_group',
                                     name_bounds=row['name']['glyph_bounds']))
            else:
                unique.append(row)
        rows = unique
        legacy,_=observations(item,rgb,observed_slots=observed_slots)
        original={tuple(row['point']):row for row in legacy}
        rows=[original.get(tuple(row['point']),row) for row in rows]
        occupied={tuple(row['point']) for row in rows}
        rows.extend(row for row in legacy if tuple(row['point']) not in occupied)
    return rows, rejected


def agreed_word(pair, pattern):
    if len(pair) != 2:
        return None
    tokens = [str(word.get('text', '')).strip() for word in pair]
    if tokens[0] != tokens[1] or not pattern.fullmatch(tokens[0]):
        return None
    for word in pair:
        score = word.get('score')
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not .9 <= score <= 1:
            return None
    return tokens[0]


def recover_lead_owned_words(item, rgb, primary, recognize, *, observed_slots=None,
                             measured_rows=False):
    result = copy.deepcopy(primary)
    rows, rejected = observations(item, rgb,observed_slots=observed_slots,
                                  measured_rows=measured_rows)
    report = dict(observed_slots=len(rows), added=[], identity_changes=[], rejected=rejected, views=0,
                  horizontal_only=True, agreement_is_not_independent=True)
    if len(rows) > 160:
        report['rejected'].append(dict(reason='local_word_slot_budget_exceeded'))
        return result, report
    jobs = [view for row in rows for kind in ('number', 'name') for view in row[kind]['views']]
    words = []
    for start in range(0, len(jobs), 320):
        batch = recognize(jobs[start:start+320])
        if not isinstance(batch, list) or len(batch) != len(jobs[start:start+320]):
            raise ValueError('Local word recognition length mismatch')
        words.extend(batch)
    report['views'] = len(words)
    pixels = rgb.astype(np.int16)
    teal = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
            (pixels[:, :, 2] > pixels[:, :, 0]+25) & (pixels.max(axis=2) < 190))
    proposals, number_evidence = [], []
    number_counts = Counter()
    for index, row in enumerate(rows):
        readings = words[4*index:4*index+4]
        number = agreed_word(readings[:2], NUMBER)
        name = agreed_word(readings[2:], LABEL)
        if number is not None:
            number_counts[number] += 1
            # Existing names are retained, not newly accepted. Two strong
            # numeric views may repair an existing identity when both name
            # strings still match that node, even if one name score is weak.
            literals=[str(r.get('text','')).strip() for r in readings[2:]]
            scores=[r.get('score') for r in readings[2:]]
            if (literals[0]==literals[1] and LABEL.fullmatch(literals[0])
                    and any(c.isalpha() for c in literals[0])
                    and all(type(s) in (int,float) and math.isfinite(s) and 0<=s<=1 for s in scores)):
                number_evidence.append(dict(number=number,
                    name=_overlined_name(literals[0],row['name']['glyph_bounds'],teal),
                    point=row['point'],readings=readings,
                    number_bounds=row['number']['glyph_bounds'],name_bounds=row['name']['glyph_bounds']))
        if number is None or name is None or not any(c.isalpha() for c in name):
            report['rejected'].append(dict(point=row['point'], reason='local_words_not_confirmed',
                                           readings=readings))
            continue
        name = _overlined_name(name, row['name']['glyph_bounds'], teal)
        proposals.append(dict(number=number, name=name, point=row['point'],
                              number_bounds=row['number']['glyph_bounds'],
                              name_bounds=row['name']['glyph_bounds'], readings=readings))
    counts = number_counts
    if measured_rows:
        report['confirmed_words']=copy.deepcopy([
            p for p in proposals if counts[p['number']]==1])
    for old in primary:
        matches=[p for p in proposals if math.dist(old['point'],p['point'])<=2 and p['number']==old['number']]
        if len(matches)==1 and matches[0]['name']!=old['name']:
            report.setdefault('name_conflicts',[]).append(dict(existing=copy.deepcopy(old),
                proposed={k:copy.deepcopy(matches[0][k]) for k in ('number','name','point')},
                readings=matches[0]['readings']))
    changes = {}
    for index, old in enumerate(primary):
        matches = [p for p in number_evidence if math.dist(old['point'], p['point']) <= 2]
        if (len(matches) == 1 and matches[0]['name'] == old['name'] and
                matches[0]['number'] != old['number'] and counts[matches[0]['number']] == 1):
            changes[index] = matches[0]
    # Reject collisions to a fixed point; a refused move can block another move.
    while changes:
        targets = Counter(changes[i]['number'] if i in changes else p['number']
                          for i, p in enumerate(primary))
        refused = [i for i, pin in changes.items() if targets[pin['number']] != 1]
        if not refused:
            break
        for i in refused:
            report['rejected'].append(dict(point=primary[i]['point'], reason='identity_target_collision'))
            del changes[i]
    for i, pin in changes.items():
        result[i]['number'] = pin['number']
        report['identity_changes'].append(dict(before=primary[i]['number'], after=pin['number'],
                                              name=pin['name'], point=primary[i]['point'],
                                              readings=pin['readings'], number_bounds=pin['number_bounds'],
                                              name_bounds=pin['name_bounds'],
                                              reason='confirmed_number_preserved_existing_name'))
    for pin in proposals:
        if counts[pin['number']] != 1 or any(pin['number'] == p['number'] or
                math.dist(pin['point'], p['point']) <= 2 for p in result):
            report['rejected'].append(dict(point=pin['point'], number=pin['number'], reason='occupied_or_duplicate'))
            continue
        result.append({k: copy.deepcopy(pin[k]) for k in ('number', 'name', 'point')})
        report['added'].append(pin)
    return result, report
