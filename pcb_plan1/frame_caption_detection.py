"""Read complete pin captions in source bank tiles with the installed OCR.

This path detects words before assigning number/function roles. It neither
erases coloured strokes nor depends on colour-connected glyph components.
"""
import hashlib
import math
import re
import statistics
from collections import Counter,defaultdict
import cv2
from .visible_ic_pins import NUMBER,LABEL


def detection_proof(proof):
    return bool(proof and proof.get('two_view_detection') is True and
                proof.get('crop_boundary_clear') is True and proof.get('source_pixels_modified') is False)


def _caption_bank(body, bank, include_irregular):
    """Permit reading a variable-spacing bank, without authorizing contacts.

    Equal physical stub lengths establish the text column. They do not imply
    equal pin spacing, consecutive numbers, or electrical ownership. Conflicting
    endpoint clusters remain unresolved rather than selecting a first winner.
    """
    if bank['regular']:return bank
    if not include_irregular or body.get('ink_family')!='red':return None
    slots=bank['slots'];stroke=body['frame']['stroke_width']
    if len(slots)<3:return None
    groups={tuple(i for i,s in enumerate(slots) if abs(s['observed_length']-anchor['observed_length'])<=stroke)
            for anchor in slots}
    largest=max(map(len,groups));winners=[g for g in groups if len(g)==largest]
    if largest<3 or largest<.75*len(slots) or len(winners)!=1:return None
    kept=[slots[i] for i in winners[0]];axis=1 if bank['side'] in ['left','right'] else 0
    coordinates=sorted(s['point'][axis] for s in kept)
    gaps=[b-a for a,b in zip(coordinates,coordinates[1:])]
    if min(gaps)<3*stroke:return None
    return dict(bank,slots=kept,pitch=statistics.median(gaps),variable_spacing_observation=True)


def detect_caption_observations(rgb,inventory,reader,*,max_views=128,include_vertical=False,include_irregular=False):
    if type(max_views) is not int or not 2<=max_views<=256:raise ValueError('Bounded frame caption views required')
    if type(include_vertical) is not bool:raise ValueError('Vertical caption detection requires boolean opt-in')
    if type(include_irregular) is not bool:raise ValueError('Variable-spacing caption detection requires boolean opt-in')
    result=dict(observations=[],proposals=[],rejected=[],deferred=[],views=0,cells=0,
                image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),identities_committed=False,electrical_changes=False)
    if not callable(reader):return result
    h,w=rgb.shape[:2];jobs=[];tiles=[]
    for body in inventory['bodies']:
        walls=body['frame']['walls'];stroke=body['frame']['stroke_width'];width=walls['right'][0]-walls['left'][1]
        for original_bank in body['banks']:
            bank=_caption_bank(body,original_bank,include_irregular)
            if bank is None:continue
            if bank['side'] not in ['left','right']:
                if include_vertical and bank['side'] in ['top','bottom']:
                    pitch=bank['pitch'];side=bank['side'];edge=walls[side][0 if side=='top' else 1]
                    inner=min((walls['bottom'][0]-walls['top'][1])/2,8*pitch);outer=4*pitch
                    y1,y2=(max(0,math.floor(edge-outer)),min(h,math.ceil(edge+inner))) if side=='top' else (max(0,math.floor(edge-inner)),min(h,math.ceil(edge+outer)))
                    ordered=sorted(bank['slots'],key=lambda s:s['point'][0])
                    for start in range(0,len(ordered),8):
                        slots=ordered[start:start+8];x1=max(0,math.floor(slots[0]['point'][0]-pitch));x2=min(w,math.ceil(slots[-1]['point'][0]+pitch))
                        if x2-x1<4 or y2-y1<4:continue
                        raw=rgb[y1:y2,x1:x2]
                        # Both source orientations are eligible. Strong conflicting
                        # identities are rejected below rather than ranked.
                        for turns in [1,3]:
                            if len(jobs)+2>max_views:
                                result['deferred'].append(dict(component=body['component'],side=side,reason='view_budget'));continue
                            rotated=cv2.rotate(raw,cv2.ROTATE_90_CLOCKWISE if turns==1 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                            offset=len(jobs)
                            jobs.extend(cv2.resize(rotated,None,fx=4,fy=4,interpolation=mode) for mode in [cv2.INTER_CUBIC,cv2.INTER_NEAREST])
                            tiles.append(dict(body=body,bank=bank,slots=slots,bounds=[x1,y1,x2,y2],offset=offset,
                                quarter_turns=turns,source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
                continue
            pitch=bank['pitch'];side=bank['side'];edge=walls[side][0 if side=='left' else 1]
            inner=min(width/2,8*pitch);outer=4*pitch
            x1,x2=(max(0,math.floor(edge-outer)),min(w,math.ceil(edge+inner))) if side=='left' else (max(0,math.floor(edge-inner)),min(w,math.ceil(edge+outer)))
            ordered=sorted(bank['slots'],key=lambda s:s['point'][1])
            for start in range(0,len(ordered),8):
                if len(jobs)+2>max_views:result['deferred'].append(dict(component=body['component'],side=side,reason='view_budget'));continue
                slots=ordered[start:start+8];y1=max(0,math.floor(slots[0]['point'][1]-pitch));y2=min(h,math.ceil(slots[-1]['point'][1]+pitch))
                if x2-x1<4 or y2-y1<4:continue
                raw=rgb[y1:y2,x1:x2];offset=len(jobs)
                jobs.extend(cv2.resize(raw,None,fx=4,fy=4,interpolation=mode) for mode in [cv2.INTER_CUBIC,cv2.INTER_NEAREST])
                tiles.append(dict(body=body,bank=bank,slots=slots,bounds=[x1,y1,x2,y2],offset=offset,source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    try:
        reads=reader(jobs)
        if not isinstance(reads,list) or len(reads)!=len(jobs):raise ValueError('Caption detector output length mismatch')
    except (ValueError,TypeError,RuntimeError) as error:
        result['rejected'].append(dict(reason='reader_failure',error_type=type(error).__name__));return result
    result['views']=len(jobs);cells=defaultdict(lambda:defaultdict(list));body_by={b['component']:b for b in inventory['bodies']}
    for tile in tiles:
        x,y,z,v=tile['bounds'];pools=[]
        for detected in reads[tile['offset']:tile['offset']+2]:
            pool=[]
            for word in detected:
                text=word.get('text');score=word.get('score');box=word.get('bbox')
                if not isinstance(text,str) or not text.strip() or type(score) not in (int,float) or not math.isfinite(score) or not .99<=score<=1:continue
                if not isinstance(box,(list,tuple)) or len(box)!=4 or any(type(n) not in (int,float) or not math.isfinite(n) for n in box):continue
                a,b,c,d=[float(n)/4 for n in box]
                turns=tile.get('quarter_turns',0)
                vw,vh=(v-y,z-x) if turns else (z-x,v-y)
                if not 1<a<c<vw-1 or not 1<b<d<vh-1:continue
                if turns==1:a,b,c,d=b,v-y-c,d,v-y-a
                elif turns==3:a,b,c,d=z-x-d,a,z-x-b,c
                pool.append(dict(text=text.strip(),score=score,bbox=[x+a,y+b,x+c,y+d]))
            pools.append(pool)
        for first in pools[0]:
            matches=[second for second in pools[1] if second['text']==first['text'] and max(abs(a-b) for a,b in zip(first['bbox'],second['bbox']))<=2]
            if len(matches)!=1:continue
            reverse=[word for word in pools[0] if word['text']==matches[0]['text'] and max(abs(a-b) for a,b in zip(word['bbox'],matches[0]['bbox']))<=2]
            if len(reverse)!=1:continue
            body=tile['body'];bank=tile['bank'];side=bank['side'];walls=body['frame']['walls'];box=first['bbox'];role=None
            vertical=side in ['top','bottom']
            if NUMBER.fullmatch(first['text']) and ((side=='left' and box[2]<=walls['left'][0]) or (side=='right' and box[0]>=walls['right'][1]) or
                (side=='top' and box[3]<=walls['top'][0]) or (side=='bottom' and box[1]>=walls['bottom'][1])):role='number'
            inside=(walls['top'][1]<=box[1] and box[3]<=walls['bottom'][0]) if vertical else (walls['left'][1]<=box[0] and box[2]<=walls['right'][0])
            if LABEL.fullmatch(re.sub(r'\s+','',first['text'])) and inside:role='name'
            if role is None:continue
            axis=0 if vertical else 1
            centre=(box[axis]+box[axis+2])/2;distances=sorted((abs(s['point'][axis]-centre),i,s) for i,s in enumerate(bank['slots']))
            distance,_,slot=distances[0]
            if distance>.6*bank['pitch'] or (len(distances)>1 and distances[1][0]-distance<body['frame']['stroke_width']):continue
            if slot not in tile['slots']:continue
            proof=dict(two_view_detection=True,crop_boundary_clear=True,source_pixels_modified=False,
                whole_global_components=False,bounds=tile['bounds'],glyph_bounds=box,role=role,
                observed_lead_endpoint=list(slot['point']),source_crop_sha256=tile['source_crop_sha256'])
            if vertical:proof['source_quarter_turns']=tile['quarter_turns']
            if bank.get('variable_spacing_observation'):proof['variable_spacing_bank']=True
            key=(body['component'],side,tuple(slot['point']))
            if vertical and any(row['text']==first['text'] and max(abs(a-b) for a,b in zip(row['proof']['glyph_bounds'],box))<=2 for row in cells[key][role]):continue
            cells[key][role].append(dict(text=first['text'],reads=[first,matches[0]],proof=proof))
    for (cid,side,point),roles in cells.items():
        # Never concatenate detector fragments or choose among competing words.
        if len(roles['number'])!=1 or len(roles['name'])!=1:continue
        number,name=roles['number'][0],roles['name'][0]
        row=dict(component=cid,body_bbox=list(body_by[cid]['bbox']),side=side,point=list(point),
                 confirmed_number=number['text'],strong_name=name['text'],name=name['text'],
                 number_readings=number['reads'],name_readings=name['reads'],number_proof=number['proof'],name_proof=name['proof'])
        result['observations'].append(row)
    counts=Counter((r['component'],r['confirmed_number']) for r in result['observations'])
    result['observations']=[r for r in result['observations'] if counts[r['component'],r['confirmed_number']]==1]
    result['proposals']=[dict(r,number=r['confirmed_number'],identity_basis='two_detected_source_views') for r in result['observations']]
    result['cells']=len(result['observations'])
    return result
