"""Bind literal model-shaped captions to source frames, without a model table.

An accepted word is still a caption observation. It does not establish a
manufacturer identity, a printed reference, a component type or pin function.
"""
import math

from .caption_row_geometry import complete_caption_neighbourhood
from .model_caption_tokens import model_caption_candidate
from .source_frame_identity import _agree, _caption_owner_score
from .source_frame_references import observe_frame_references, reference_views, _inside,caption_projection_overlaps
from .unique_body_assignment import forced_owners


def model_owner(body,word,*,strict_projection=False):
    if not strict_projection:return _caption_owner_score(body,word,'model') is not None
    a,b,c,d=body['bbox'];x,y,z,v=word['bbox']
    central=(a+.25*(c-a)<=x<z<=c-.25*(c-a) and b+.25*(d-b)<=y<v<=d-.25*(d-b))
    return central or caption_projection_overlaps(body,word)


def observe_frame_model_captions(rgb, inventory, texts, reader, *, max_words=128,strict_projection=False):
    if type(strict_projection) is not bool:raise ValueError('Caption projection requires boolean opt-in')
    # Revalidate every wall and outward source continuation, including mixed
    # ink families. Do not reuse the older regular-bank/known-model observer.
    base=observe_frame_references(rgb,inventory,[],None,max_words=max_words)
    bodies=base['source_bodies']
    result=dict(image_sha256=base['image_sha256'],source_bodies=bodies,
                observations=[],ownership=[],unresolved=[],rejected=base['rejected'],views=0,
                creates_official_components=False,manufacturer_identity_resolved=False,
                electrical_contacts_authorized=False,source_pixels_modified=False)
    containers={b['body_index'] for b in bodies for q in bodies
                if b is not q and _inside(q['bbox'],b['bbox'])}
    jobs=[];work=[]
    for word in texts:
        token=word.get('text');score=word.get('score')
        if (not model_caption_candidate(token)['eligible'] or type(score) not in (int,float)
                or not math.isfinite(score) or not .9<=score<=1):continue
        measured=complete_caption_neighbourhood(rgb,word)
        if measured is None:
            result['rejected'].append(dict(text=token,reason='complete_source_word_not_observed'));continue
        eligible=[b['body_index'] for b in bodies if model_owner(b,measured,strict_projection=strict_projection)]
        if not eligible:continue
        if any(r['word']['bbox']==measured['bbox'] for r in work):continue
        if len(work)>=max_words:
            result['rejected'].append(dict(reason='word_budget'));continue
        views=reference_views(rgb,measured)
        if views is None:
            result['rejected'].append(dict(text=token,reason='source_view_not_confirmed'));continue
        work.append(dict(word=measured,candidates=eligible,offset=len(jobs)));jobs.extend(views)
    if not callable(reader) or not jobs:
        result['unresolved']=[dict(body_index=b['body_index'],reason='no_confirmed_model_caption') for b in bodies]
        return result
    reads=[]
    try:
        for start in range(0,len(jobs),64):
            part=reader(jobs[start:start+64])
            if not isinstance(part,list) or len(part)!=len(jobs[start:start+64]):
                raise ValueError('Source recognition count mismatch')
            reads.extend(part)
    except (TypeError,ValueError,RuntimeError) as error:
        result['rejected'].append(dict(reason='source_reader_failure',error_type=type(error).__name__))
        return result
    result['views']=len(jobs);confirmed=[];graph={}
    for row in work:
        reading=reads[row['offset']:row['offset']+2];word=row['word']
        record=dict(source_word=word,readings=reading,candidates=row['candidates'],confirmed=False)
        result['observations'].append(record)
        if not _agree(reading,.95) or reading[0]['text'].strip()!=word['text'].strip():continue
        record['confirmed']=True
        if any(j in containers for j in row['candidates']):
            record['reason']='containing_frame_ownership';continue
        graph[str(len(confirmed))]=[str(j) for j in row['candidates']];confirmed.append(record)
    assignment=forced_owners(graph,max_words=max_words);result['assignment']=assignment
    for wi,bi in assignment['forced'].items():
        evidence=confirmed[int(wi)]
        result['ownership'].append(dict(body_index=int(bi),model_caption_literal=evidence['readings'][0]['text'].strip(),
            evidence=evidence,reference=None,category=None,pins=[],manufacturer_identity_resolved=False,
            electrical_contacts_authorized=False))
    owned={r['body_index'] for r in result['ownership']}
    result['unresolved']=[dict(body_index=b['body_index'],reason='containing_frame_ownership' if b['body_index'] in containers
                              else 'model_caption_not_forced') for b in bodies if b['body_index'] not in owned]
    return result
