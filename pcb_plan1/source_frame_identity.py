"""Bind a measured rectangular device to independent source caption fields.

Frame/lead evidence supplies the box hypothesis, not manufacturer function.
Printed pin identities are deliberately a later stage. Reference and model
may occupy opposite edges of a tall device; they need not be adjacent words.
Proposals here never edit predictions or authorize electrical contacts.
"""
import hashlib
import math
import re
import copy
from collections import Counter
import numpy as np
import cv2
from .caption_row_geometry import measured_caption_row
from .symbol_caption_ownership import REFERENCE,owner_score
from .segment import classify_designator
from .power import classify_power_label
from .measured_terminal_banks import measured_frame,_side_leads


def _reference_role(token):
    return bool(REFERENCE.fullmatch(token) and (classify_designator(token) in
        {'box','led','d','pin','switch','mosfet'} or re.fullmatch(r'Q[0-9]+[A-Za-z]?',token)))


def _agree(reads,threshold):
    return (len(reads)==2 and all(isinstance(r,dict) and isinstance(r.get('text'),str)
        and type(r.get('score')) in (int,float) and math.isfinite(r['score']) and threshold<=r['score']<=1 for r in reads)
        and bool(reads[0]['text'].strip()) and reads[0]['text'].strip()==reads[1]['text'].strip())


def complete_row_views(rgb,word):
    """A complete measured word may adjoin unrelated coloured frame ink.

    Validate the row's original pixel proof. Keep the original crop unchanged;
    touching frame strokes do not turn complete blue letters into clipped text.
    Achromatic/shared-ink ambiguity remains the row observer's responsibility.
    """
    proof=word.get('measured_word_extent',{})
    if proof.get('complete_row') is not True or proof.get('source_pixels_modified') is not False:return None
    bounds=word.get('recognition_bbox')
    if not bounds:return None
    def crop(box):
        a,b,c,d=box
        return rgb[max(0,math.floor(b)-3):min(rgb.shape[0],math.ceil(d)+3),
                   max(0,math.floor(a)-3):min(rgb.shape[1],math.ceil(c)+3)]
    original=crop(bounds)
    if hashlib.sha256(original.tobytes()).hexdigest()!=proof.get('source_crop_sha256'):return None
    patch=crop(word['bbox'])
    if not patch.size:return None
    mono=cv2.threshold(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    return [cv2.resize(cv2.copyMakeBorder(v,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255)),None,
                      fx=4,fy=4,interpolation=cv2.INTER_CUBIC) for v in (patch,cv2.cvtColor(mono,cv2.COLOR_GRAY2RGB))]


def _caption_owner_score(body,word,role):
    outside=owner_score(body,word,word)
    if outside is not None or role!='model':return outside
    a,b,c,d=body['bbox'];x,y,z,v=word['bbox']
    # Central model captions are distinct from edge pin captions. A model
    # lexicon hit still requires two source readings and unique ownership.
    if a+.25*(c-a)<=x<z<=c-.25*(c-a) and b+.25*(d-b)<=y<v<=d-.25*(d-b):
        return abs((x+z-a-c)/2)/(c-a)+abs((y+v-b-d)/2)/(d-b)
    return None


def observe_frame_identities(rgb,inventory,texts,reader,known_models,*,max_words=128):
    if type(max_words) is not int or not 1<=max_words<=256:raise ValueError('Bounded source caption inventory required')
    models={s.strip().upper() for s in known_models if isinstance(s,str) and s.strip()}
    result=dict(proposals=[],model_only_bodies=[],unresolved=[],rejected=[],views=0,word_observations=[],
                creates_official_components=False,electrical_changes=False,image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
    p=rgb.astype(np.int16)
    masks={'red':(p[:,:,0]>p[:,:,1]+25)&(p[:,:,0]>p[:,:,2]+20)&(p[:,:,0]>90),
           'neutral':(p.max(2)-p.min(2)<=25)&(p.max(2)<160)}
    bodies=[]
    for b in inventory['bodies']:
        if b.get('ink_family') not in masks:continue
        fresh=measured_frame(masks[b['ink_family']],b['bbox'])
        if fresh is None or fresh['walls']!=b['frame']['walls']:continue
        banks=[]
        for side in ['left','right','top','bottom']:
            slots=_side_leads(masks[b['ink_family']],fresh,side)
            if not slots:continue
            axis=1 if side in ['left','right'] else 0
            values=sorted(s['point'][axis] for s in slots);gaps=np.diff(values)
            pitch=float(np.median(gaps)) if len(gaps) else 0
            regular=len(slots)>=3 and pitch>=3*fresh['stroke_width'] and float(np.mean(abs(gaps/pitch-np.round(gaps/pitch))<=.15))>=.85
            banks.append(dict(side=side,slots=slots,pitch=pitch or None,regular=bool(regular)))
        if not any(bank['regular'] for bank in banks):continue
        bodies.append(dict(b,frame=fresh,banks=banks))
    if len(bodies)>256:raise ValueError('Bounded source frame count required')
    result['source_bodies']=bodies
    if not callable(reader):
        result['unresolved']=[dict(body_index=i,reason='source_reader_unavailable') for i in range(len(bodies))]
        return result
    jobs=[];work=[]
    for word in texts:
        token=word.get('text');score=word.get('score')
        if not isinstance(token,str) or type(score) not in (int,float) or not math.isfinite(score) or not .9<=score<=1:continue
        token=token.strip()
        # Library keys also include generic U1/USB1 symbols and supply names.
        # A lexicon hit alone cannot turn a reference or rail into a model.
        if _reference_role(token):role='reference'
        elif (classify_designator(token) is not None or classify_power_label(token) is not None
              or token.upper() in {'VSS','VEE','AGND','DGND','NC','DNC'}):role=None
        else:role='model' if token.upper() in models else None
        if role is None or 'bbox' not in word:continue
        measured=measured_caption_row(rgb,word,expanded_colours=True)
        if measured is None:
            result['rejected'].append(dict(text=token,reason='complete_caption_row_not_observed'));continue
        if not any(_caption_owner_score(body,measured,role) is not None for body in bodies):continue
        if role=='reference' and measured['measured_word_extent']['ink_family']=='magenta':continue
        if any(row['role']==role and row['word']['text'].strip()==token and
               max(abs(a-b) for a,b in zip(row['word']['bbox'],measured['bbox']))<=2 for row in work):continue
        if len(work)>=max_words:result['rejected'].append(dict(reason='word_budget'));continue
        views=complete_row_views(rgb,measured)
        if views is None:
            result['rejected'].append(dict(text=token,reason='source_word_view_boundary',bbox=measured['bbox']));continue
        work.append(dict(word=measured,role=role,offset=len(jobs)));jobs.extend(views)
    if not jobs:
        result['unresolved']=[dict(body_index=i,reason='no_eligible_source_caption_words') for i in range(len(bodies))]
        return result
    try:
        readings=[]
        for start in range(0,len(jobs),64):
            part=reader(jobs[start:start+64])
            if not isinstance(part,list) or len(part)!=len(jobs[start:start+64]):raise ValueError('Caption view count mismatch')
            readings.extend(part)
    except (TypeError,ValueError,RuntimeError) as error:
        result['rejected'].append(dict(reason='source_reader_failure',error_type=type(error).__name__));return result
    result['views']=len(jobs);owned={}
    for row in work:
        word=row['word'];role=row['role'];reads=readings[row['offset']:row['offset']+2]
        record=dict(role=role,source_word=word,readings=reads,accepted=False);result['word_observations'].append(record)
        if not _agree(reads,.99 if role=='reference' else .95):continue
        token=reads[0]['text'].strip()
        if (role=='reference' and not _reference_role(token)) or (role=='model' and token.upper() not in models):continue
        candidates=sorted((score,i) for i,b in enumerate(bodies) if (score:=_caption_owner_score(b,word,role)) is not None)
        if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<=.5:
            record['reason']='ambiguous_body_owner';continue
        score,index=candidates[0];record.update(accepted=True,owner=index)
        owned.setdefault(index,{}).setdefault(role,[]).append(dict(text=token,word=word,readings=reads,score=score))
    proposals=[]
    for index,b in enumerate(bodies):
        fields=owned.get(index,{})
        refs=fields.get('reference',[]);names=fields.get('model',[])
        refs=sorted(refs,key=lambda r:r['score'])
        if not refs and len({n['text'] for n in names})==1:
            result['model_only_bodies'].append(dict(body_index=index,reference=None,model=names[0]['text'],
                category='box',bbox=list(b['bbox']),source_frame=b,model_evidence=names[0],
                category_basis='measured_rectangular_frame_and_regular_lead_bank',
                reference_identity_resolved=False,pins=[],electrical_contacts_authorized=False))
        if not refs or len(refs)>1 and refs[1]['score']-refs[0]['score']<=.5:
            result['unresolved'].append(dict(body_index=index,reason='reference_not_uniquely_confirmed'));continue
        if len({n['text'] for n in names})>1:
            result['unresolved'].append(dict(body_index=index,reason='competing_source_models'));continue
        ref=refs[0];name=names[0] if names else None
        proposals.append(dict(reference=ref['text'],category='box',model=name['text'] if name else None,
            bbox=list(b['bbox']),source_frame=b,reference_evidence=ref,model_evidence=name,
            category_basis='measured_rectangular_frame_and_regular_lead_bank',
            model_identity_resolved=name is not None,printed_model_absence_verified=False,
            pin_identity_required=True,pins=[],electrical_contacts_authorized=False))
    counts=Counter(p['reference'] for p in proposals)
    result['proposals']=[p for p in proposals if counts[p['reference']]==1]
    result['unresolved'].extend(dict(reference=p['reference'],reason='repeated_reference') for p in proposals if counts[p['reference']]!=1)
    return result


def merge_model_only_frames(detections,review,rgb):
    """Retain source-confirmed model-only boxes without fabricating terminals.

    No old component, power node, pin or net is removed or rewritten. An
    anonymous internal key is explicitly distinct from a printed reference.
    """
    if review.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():
        raise ValueError('Frame identities belong to another image')
    result=copy.deepcopy(detections);report=dict(added=[],existing=[],deferred=[],pins_added=0)
    refs={d.get('designator') for d in result}
    fresh=observe_frame_identities(rgb,dict(bodies=[p['source_frame'] for p in review.get('model_only_bodies',[])]),[],None,[])['source_bodies']
    for proposal in review.get('model_only_bodies',[]):
        box=proposal['bbox'];evidence=proposal['model_evidence'];model=proposal['model']
        if (proposal.get('reference') is not None or proposal.get('category')!='box'
            or not any(b['bbox']==box for b in fresh) or _caption_owner_score(proposal['source_frame'],evidence['word'],'model') is None
            or not _agree(evidence['readings'],.95) or evidence['readings'][0]['text'].strip()!=model
            or complete_row_views(rgb,evidence['word']) is None):
            report['deferred'].append(dict(model=model,reason='unverified_source_model'));continue
        def inside(a,b):return b[0]<=a[0]<a[2]<=b[2] and b[1]<=a[1]<a[3]<=b[3]
        def iou(a,b):
            area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
            return area/union if union>0 else 0
        overlap=[d for d in result if iou(d['bbox'],box)>=.8]
        if overlap:
            report['existing'].append(dict(model=model,references=[d.get('designator') for d in overlap]));continue
        nested=[d for d in result if d.get('type') not in {'gnd','v','net_input','net_output'} and inside(d['bbox'],box)]
        containers=[d for d in result if d.get('type')=='box' and inside(box,d['bbox'])]
        if nested or containers:
            report['deferred'].append(dict(model=model,reason='nested_existing_component'));continue
        index=1
        while f'UNRESOLVED_MODEL_FRAME_{index:04d}' in refs:index+=1
        key=f'UNRESOLVED_MODEL_FRAME_{index:04d}';refs.add(key)
        result.append(dict(designator=key,type='box',name=model,value=None,bbox=list(box),
            centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],pins=[],
            score=min(r['score'] for r in evidence['readings']),
            text_anchor=dict(evidence['word'],source='observed_model_caption'),
            source_model_only_frame=copy.deepcopy(proposal)))
        report['added'].append(dict(reference=key,printed_reference=None,model=model,bbox=list(box)))
    return result,report


def append_model_only_output(official,review,rgb,y_origin):
    """A model-only observation has no authority to change electrical output."""
    existing=[]
    for key,component in official['components'].items():
        a,b,c,d=component['bbox']
        existing.append(dict(designator=key,type=component['type'],bbox=[a,y_origin-d,c,y_origin-b]))
    merged,audit=merge_model_only_frames(existing,review,rgb)
    result=copy.deepcopy(official)
    for device in merged[len(existing):]:
        a,b,c,d=device['bbox']
        result['components'][device['designator']]=dict(type='box',name=device['name'],Name=device['name'],
            value=None,bbox=[a,y_origin-d,c,y_origin-b])
    return result,audit
