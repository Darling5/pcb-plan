"""Read exterior model captions with ownership before applying pin-name facts."""
import hashlib
import math
from collections import defaultdict
import re

import cv2
from .terminal_bank_words import label_components,_row_groups


def _key(s):return re.sub(r'\s+','',s).upper()


def _model_caption(text):
    key=_key(text)
    if re.fullmatch(r'(?:U|IC|USB|J|CN|P)[0-9]+',key):return False
    # A library key can itself be a mislabelled frequency/value annotation.
    # Reading it reliably does not turn that annotation into a chip model.
    return re.fullmatch(r'[0-9]+(?:\.[0-9]+)?(?:HZ|KHZ|MHZ|GHZ|V|MV|A|MA|UA|OHM|KOHM|MOHM|UF|NF|PF)',key) is None


def observe_bank_models(rgb,inventory,library,reader,*,recognizer=None,max_views=128):
    if type(max_views) is not int or not 4<=max_views<=256:raise ValueError('Bounded caption view budget required')
    result=dict(models={},rejected=[],views=0,observations=[])
    if not callable(reader):return result
    aliases=defaultdict(list)
    for model,pins in library.items():
        if pins and _model_caption(model):aliases[_key(model)].append(model)
    canonical={}
    for key,models in aliases.items():
        if all(library[m]==library[models[0]] for m in models):canonical[key]=models[0]
    jobs=[];regions=[];h,w=rgb.shape[:2];image_sha=hashlib.sha256(rgb.tobytes()).hexdigest()
    components=label_components(rgb) if callable(recognizer) else []
    glyph_jobs=[];glyph_regions=[]
    for body in inventory['bodies']:
        if not any(b['regular'] for b in body['banks']):continue
        a,b,c,d=body['bbox'];stroke=body['frame']['stroke_width'];reach=max(8*stroke,min(c-a,d-b)/2);margin=max(8*stroke,(c-a)/4)
        bounds=[[max(0,math.floor(a-margin)),max(0,math.floor(b-reach)),min(w,math.ceil(c+margin)),math.floor(b)],
                [max(0,math.floor(a-margin)),math.ceil(d),min(w,math.ceil(c+margin)),min(h,math.ceil(d+reach))]]
        for box in bounds:
            if len(jobs)+len(glyph_jobs)+2>max_views:result['rejected'].append(dict(component=body['component'],reason='view_budget'));continue
            x,y,z,v=box
            if not x<z or v-y<4:continue
            raw=rgb[y:v,x:z];offset=len(jobs)
            jobs.extend(cv2.resize(raw,None,fx=3,fy=3,interpolation=mode) for mode in [cv2.INTER_CUBIC,cv2.INTER_NEAREST])
            regions.append(dict(component=body['component'],body_bbox=body['bbox'],bounds=box,offset=offset,source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
            for group in _row_groups(components,y,v,x,z):
                a1,b1,c1,d1=group['bbox'];font=d1-b1
                if font<2 or not 3*font<=c1-a1<=30*font or len(glyph_jobs)+len(jobs)+2>max_views:continue
                crop=rgb[max(0,b1-1):min(h,d1+1),max(0,a1-1):min(w,c1+1)]
                padded=cv2.copyMakeBorder(crop,3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255))
                offset=len(glyph_jobs)
                glyph_jobs.extend(cv2.resize(padded,None,fx=4,fy=4,interpolation=mode) for mode in [cv2.INTER_CUBIC,cv2.INTER_NEAREST])
                glyph_regions.append(dict(component=body['component'],body_bbox=body['bbox'],bounds=group['bbox'],offset=offset,source_crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest()))
    try:
        views=reader(jobs)
        if not isinstance(views,list) or len(views)!=len(jobs):raise ValueError('Model caption view count mismatch')
    except (ValueError,TypeError,RuntimeError) as error:
        result['rejected'].append(dict(reason='reader_failure',error_type=type(error).__name__));return result
    result['views']=len(jobs);claims=defaultdict(list)
    if callable(recognizer) and glyph_jobs:
        try:
            glyph_reads=recognizer(glyph_jobs)
            if not isinstance(glyph_reads,list) or len(glyph_reads)!=len(glyph_jobs):raise ValueError('Caption recognition count mismatch')
        except (ValueError,TypeError,RuntimeError) as error:
            result['rejected'].append(dict(reason='caption_recognizer_failure',error_type=type(error).__name__));glyph_reads=[]
        result['views']+=len(glyph_jobs)
        for region in glyph_regions:
            pair=glyph_reads[region['offset']:region['offset']+2]
            result['observations'].append(dict(component=region['component'],bounds=region['bounds'],readings=pair,source='whole_glyphs'))
            if len(pair)!=2 or any(not isinstance(r.get('text'),str) or type(r.get('score')) not in (int,float) or not .95<=r['score']<=1 for r in pair):continue
            key=_key(pair[0]['text'])
            if key not in canonical or _key(pair[1]['text'])!=key:continue
            claims[region['component']].append(dict(component=region['component'],model=canonical[key],body_bbox=region['body_bbox'],readings=[dict(r,bbox=region['bounds']) for r in pair],image_sha256=image_sha,source_crop_sha256=region['source_crop_sha256'],verified=True))
    for region in regions:
        words=[];x,y,z,v=region['bounds']
        result['observations'].append(dict(component=region['component'],bounds=region['bounds'],readings=views[region['offset']:region['offset']+2],source='detector'))
        for view in views[region['offset']:region['offset']+2]:
            pool=[]
            for item in view:
                text=item.get('text');score=item.get('score');box=item.get('bbox')
                if not isinstance(text,str) or _key(text) not in canonical or type(score) not in (int,float) or not math.isfinite(score) or not .95<=score<=1:continue
                if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(type(a) in (int,float) and math.isfinite(a) for a in box):continue
                a,b,c,d=box
                if not 1<a<c<3*(z-x)-1 or not 1<b<d<3*(v-y)-1:continue
                pool.append(dict(text=text,score=score,bbox=[x+a/3,y+b/3,x+c/3,y+d/3]))
            words.append(pool)
        for first in words[0]:
            matches=[s for s in words[1] if _key(s['text'])==_key(first['text']) and math.dist([(s['bbox'][0]+s['bbox'][2])/2,(s['bbox'][1]+s['bbox'][3])/2],[(first['bbox'][0]+first['bbox'][2])/2,(first['bbox'][1]+first['bbox'][3])/2])<=3]
            if len(matches)!=1:continue
            claims[region['component']].append(dict(component=region['component'],model=canonical[_key(first['text'])],body_bbox=region['body_bbox'],readings=[first,matches[0]],image_sha256=image_sha,source_crop_sha256=region['source_crop_sha256'],verified=True))
    # Do not assign a caption word to two bodies, or choose one of two models.
    def centre(item):
        box=item['readings'][0]['bbox'];return [(box[0]+box[2])/2,(box[1]+box[3])/2]
    for cid,options in claims.items():
        if len({p['model'] for p in options})!=1:result['rejected'].append(dict(component=cid,reason='competing_models'));continue
        eligible=[p for p in options if not any(other!=cid and q['model']==p['model'] and math.dist(centre(p),centre(q))<=3
                    for other,others in claims.items() for q in others)]
        if eligible:result['models'][cid]=eligible[0]
    return result
