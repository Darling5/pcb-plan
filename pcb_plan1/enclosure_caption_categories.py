"""Bind observed enclosure, reference and manufacturer model as one proposal.

Proposals have no terminal or topology authority. Missing bodies, unknown
models and ambiguous word ownership remain unresolved; no generated IDs can
stand in for a printed reference.
"""
import hashlib
import math
from collections import Counter
from .caption_row_geometry import measured_caption_row
from .joint_caption_roles import _word_valid,source_word_views
from .part_category_facts import model_key,anchored_model_evidence
from .symbol_caption_ownership import REFERENCE,bind_symbol_captions,owner_score


def classify_enclosure_captions(rgb,observation,texts,reader,facts,*,max_words=128,semantic_model_context=False):
    if type(max_words) is not int or not 1<=max_words<=512:raise ValueError('Bounded enclosure word budget required')
    if type(semantic_model_context) is not bool:raise ValueError('Semantic model context requires boolean opt-in')
    if observation.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():raise ValueError('Enclosures belong to another image')
    result=dict(proposals=[],unresolved_devices=[],word_observations=[],rejected=[],deferred=[],views=0,creates_official_components=False,electrical_changes=False)
    if not callable(reader):return result
    bodies=[]
    for body in observation.get('bodies',[]):
        b=body.get('bbox')
        if (not isinstance(b,(list,tuple)) or len(b)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in b)
            or not 0<=b[0]<b[2]<=rgb.shape[1] or not 0<=b[1]<b[3]<=rgb.shape[0]
            or body.get('source_outline_support',0)<.95 or body.get('electrical_contacts_authorized') is not False):continue
        bodies.append(body)
    if len(bodies)>128:result['deferred'].append(dict(reason='enclosure_budget'));return result
    work=[];jobs=[];seen=set()
    for word in texts:
        if not _word_valid(word) or word['score']<.9:continue
        token=word['text'].strip()
        if not REFERENCE.fullmatch(token) and model_key(token) not in facts:continue
        measured=measured_caption_row(rgb,word)
        if measured is None:continue
        if not any(owner_score(body,measured,measured) is not None for body in bodies):continue
        key=(token,tuple(measured['bbox']))
        if key in seen:continue
        seen.add(key)
        if len(work)>=max_words:result['deferred'].append(dict(reason='word_budget'));continue
        views=source_word_views(rgb,measured)
        if views is None:continue
        work.append((measured,len(jobs)));jobs.extend(views)
    if not jobs:return result
    try:
        reads=[]
        for start in range(0,len(jobs),64):
            part=reader(jobs[start:start+64])
            if not isinstance(part,list) or len(part)!=len(jobs[start:start+64]):raise ValueError('Enclosure OCR count mismatch')
            reads.extend(part)
    except (TypeError,ValueError,RuntimeError) as error:
        result['rejected'].append(dict(reason='source_reader_failure',error_type=type(error).__name__));return result
    result['views']=len(jobs);paired=[[],[]]
    for word,offset in work:
        pair=reads[offset:offset+2]
        record=dict(source_text=word['text'],bbox=word['bbox'],readings=pair,accepted=False)
        result['word_observations'].append(record)
        selected=pair
        semantic=anchored_model_evidence(word,pair,facts) if semantic_model_context else None
        if semantic is not None:
            selected=semantic['selected'];record['semantic_evidence']=semantic
        if any(not isinstance(r,dict) or not isinstance(r.get('text'),str) or type(r.get('score')) not in (int,float)
            or not math.isfinite(r['score']) or not .95<=r['score']<=1 for r in selected):
            record['reason']='source_confidence_not_confirmed';continue
        if not selected[0]['text'].strip() or selected[0]['text'].strip()!=selected[1]['text'].strip():
            record['reason']='source_text_disagreement';continue
        record['accepted']=True
        for i,r in enumerate(selected):paired[i].append(dict(word,text=r['text'].strip(),score=r['score'],complete=True,
            observation_kind=r.get('observation_kind','fresh_source_view')))
    ownership=bind_symbol_captions(bodies,paired,known_models=set(facts));result['ownership']=ownership
    for p in ownership['reference_only']:
        result['unresolved_devices'].append(dict(reference=p['reference'],bbox=bodies[p['body_index']]['bbox'],
            category=None,reference_evidence=p['reference_word'],pins=[],electrical_contacts_authorized=False,
            reason='model_category_not_confirmed'))
    models=Counter(tuple(p['descriptor_word']['bbox']) for p in ownership['accepted'])
    for p in ownership['accepted']:
        key=model_key(p['descriptor']);fact=facts.get(key)
        if fact is None:continue
        if models[tuple(p['descriptor_word']['bbox'])]!=1:
            result['rejected'].append(dict(reference=p['reference'],reason='shared_model_word'));continue
        body=bodies[p['body_index']]
        result['proposals'].append(dict(reference=p['reference'],category=fact['category'],model=p['descriptor'],
            bbox=body['bbox'],source_enclosure=body,caption_evidence=p,fact=fact,
            pins=[],pin_identities_resolved=False,electrical_contacts_authorized=False))
    return result
