"""Classify existing source frames from owned, twice-read model captions.

This experimental review never creates a body, pin, or net. Model facts do
not supply unprinted values: output value is the freshly read source caption.
"""
import copy
import math

from .caption_row_geometry import measured_caption_row
from .joint_caption_roles import _word_valid,source_word_views
from .part_category_facts import model_key
from .power import _red_mask
from .segment import _rectangle_red_coverage


def _face(word,body):
    a,b,c,d=word['bbox'];x,y,z,w=body;f=min(c-a,d-b);cx,cy=(a+c)/2,(b+d)/2
    if x-f<=cx<=z+f and ((d<=y and y-d<=6*f) or (b>=w and b-w<=6*f)):return True
    if y-f<=cy<=w+f and ((c<=x and x-c<=6*f) or (a>=z and a-z<=6*f)):return True
    return False


def _agreed(reads,key):
    return len(reads)==2 and all(isinstance(r,dict) and type(r.get('score')) in (int,float)
        and math.isfinite(r['score']) and .95<=r['score']<=1 and key(r.get('text')) is not None for r in reads) and key(reads[0]['text'])==key(reads[1]['text'])


def review_device_categories(output,rgb,origin,texts,reader,facts,*,max_components=32):
    if type(max_components) is not int or not 1<=max_components<=128:raise ValueError('Bounded semantic review required')
    report=dict(updates=[],rejected=[],deferred=[],views=0,geometry_or_network_changes=False)
    if not callable(reader) or origin!=rgb.shape[0]:return output,report
    # Both the frame and its literal reference are independently retained.
    ink=_red_mask(rgb)|(rgb.max(axis=2)<100);bodies={}
    for cid,part in output['components'].items():
        if part['type']!='box':continue
        a,b,c,d=part['bbox'];box=[a,origin-d,c,origin-b]
        if _rectangle_red_coverage(ink,box)>=.97:bodies[cid]=box
    measured=[]
    for word in texts:
        if not _word_valid(word) or word['score']<.9:continue
        if word['text'].strip().upper() not in bodies and model_key(word['text']) not in facts:continue
        row=measured_caption_row(rgb,word)
        if row is not None and not any(row['text']==v['text'] and row['bbox']==v['bbox'] for v in measured):measured.append(row)
    models={cid:[] for cid in bodies};references={cid:[] for cid in bodies}
    for word in measured:
        owners=[cid for cid,box in bodies.items() if _face(word,box)]
        if len(owners)!=1:continue
        cid=owners[0]
        if word['text'].strip().upper()==cid:references[cid].append(word)
        if model_key(word['text']) in facts:models[cid].append(word)
    work=[];jobs=[]
    for cid in bodies:
        if len(references[cid])!=1 or len(models[cid])!=1:continue
        if len(work)>=max_components:report['deferred'].append(dict(reference=cid,reason='review_budget'));continue
        ref,model=references[cid][0],models[cid][0]
        views=[source_word_views(rgb,word) for word in [ref,model]]
        if any(v is None for v in views):report['rejected'].append(dict(reference=cid,reason='clipped_source_word'));continue
        work.append((cid,ref,model,len(jobs)));jobs.extend(views[0]+views[1])
    if not jobs:return output,report
    try:
        reads=[]
        for start in range(0,len(jobs),64):
            part=reader(jobs[start:start+64])
            if not isinstance(part,list) or len(part)!=len(jobs[start:start+64]):raise ValueError('Semantic OCR count mismatch')
            reads.extend(part)
    except (TypeError,ValueError,RuntimeError) as error:
        report['rejected'].append(dict(reason='source_reader_failure',error_type=type(error).__name__));return output,report
    report['views']=len(jobs);result=copy.deepcopy(output)
    ref_key=lambda s:s.strip().upper() if isinstance(s,str) else None
    for cid,ref,model,offset in work:
        rr,mr=reads[offset:offset+2],reads[offset+2:offset+4]
        if not (_agreed(rr,ref_key) and ref_key(rr[0]['text'])==cid and _agreed(mr,model_key)
                and model_key(mr[0]['text'])==model_key(model['text']) and model_key(mr[0]['text']) in facts):
            report['rejected'].append(dict(reference=cid,reason='source_words_not_confirmed',reference_readings=rr,model_readings=mr));continue
        fact=facts[model_key(mr[0]['text'])];literal=mr[0]['text'].strip();part=result['components'][cid]
        if part.get('value') not in (None,'',literal):
            report['rejected'].append(dict(reference=cid,reason='existing_value_conflict'));continue
        before=copy.deepcopy(part);part.update(type=fact['category'],Name=cid,value=literal)
        if 'name' in part:part['name']=cid
        report['updates'].append(dict(reference=cid,before=before,after=copy.deepcopy(part),
            reference_bbox=ref['bbox'],model_bbox=model['bbox'],reference_readings=rr,model_readings=mr,
            fact=copy.deepcopy(fact),literal_value_from_image=True))
    assert result['pins']==output['pins'] and result['nets']==output['nets']
    return result,report
