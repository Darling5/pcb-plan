"""Observe literal reference ownership on source-verified frames.

This layer consumes proposals, rechecks original pixels and reads complete
words twice. It produces ownership observations, never devices or terminals.
Neural overlap, model dictionaries and numbered lead spacing are not gates.
"""
from collections import Counter
import hashlib
import math

import cv2
import numpy as np

from .caption_row_geometry import complete_caption_neighbourhood
from .measured_terminal_banks import measured_frame
from .source_frame_identity import complete_row_views, _reference_role, _agree
from .source_frame_verification import source_frame_masks, wall_continuations
from .symbol_caption_ownership import owner_score
from .unique_body_assignment import forced_owners


def _inside(a, b):
    return b[0] <= a[0] < a[2] <= b[2] and b[1] <= a[1] < a[3] <= b[3]


def caption_projection_overlaps(body,word):
    """An external caption projects onto its claimed face, with font margin.

    A long vertical region must not claim a word far beyond its ends merely
    because the word happens to lie near its extended infinite side line.
    """
    a,b,c,d=body['bbox'];x,y,z,v=word['bbox'];font=v-y
    if font<=0:return False
    vertical=max(y,b-font)<=min(v,d+font)
    horizontal=max(x,a-font)<=min(z,c+font)
    return ((-1<=x-c<=3*font or -1<=a-z<=3*font) and vertical
            or (-1<=y-d<=3*font or -1<=b-v<=3*font) and horizontal)


def reference_owner(body, word,*,strict_projection=False):
    """Geometric eligibility only; distances never break ownership ties."""
    exterior=(caption_projection_overlaps(body,word) if strict_projection else owner_score(body,word,word) is not None)
    if exterior:
        return True
    a,b,c,d=body['bbox']; x,y,z,v=word['bbox']; font=v-y
    # Printed references can lie inside the upper/lower centre of a frame.
    # Exclude side pin-caption corridors and the central functional diagram.
    return (a+.25*(c-a) <= x < z <= c-.25*(c-a)
            and b < y < v < d and font > 0
            and min(y-b, d-v) <= 2*font)


def reference_views(rgb, word):
    """Preserve small-glyph antialiasing in RGB4x and gray6x views.

    Reuse the original complete-row pixel proof; thresholding is deliberately
    absent because low-resolution strokes carry useful gray edge pixels.
    These are correlated views of one source, not independent ground truth.
    """
    checked=complete_row_views(rgb,word)
    if checked is None:return None
    a,b,c,d=word['bbox']
    patch=rgb[max(0,math.floor(b)-3):min(rgb.shape[0],math.ceil(d)+3),
              max(0,math.floor(a)-3):min(rgb.shape[1],math.ceil(c)+3)]
    gray=cv2.cvtColor(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    second=cv2.resize(cv2.copyMakeBorder(gray,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255)),
                      None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC)
    return [checked[0],second]


def observe_frame_references(rgb, inventory, texts, reader, *, max_words=128,strict_projection=False):
    if type(strict_projection) is not bool:raise ValueError('Caption projection requires boolean opt-in')
    if type(max_words) is not int or not 1 <= max_words <= 256:
        raise ValueError('Bounded source word budget required')
    if len(inventory.get('regions', [])) > 128:
        raise ValueError('Bounded source frame inventory required')
    digest=hashlib.sha256(rgb.tobytes()).hexdigest()
    if inventory.get('image_sha256') != digest:
        raise ValueError('Frame inventory belongs to different source pixels')
    result=dict(image_sha256=digest, source_bodies=[], observations=[], ownership=[],
                rejected=[], unresolved=[], views=0, creates_official_components=False,
                electrical_contacts_authorized=False, source_pixels_modified=False)
    masks=source_frame_masks(rgb); masks['mixed']=np.logical_or.reduce(list(masks.values()))
    for i, body in enumerate(inventory.get('regions', [])):
        family=body.get('ink_family')
        fresh=measured_frame(masks[family], body['bbox']) if family in masks else None
        if (fresh is None or fresh['walls'] != body.get('frame',{}).get('walls')
                or len(wall_continuations(masks['mixed'], fresh)) < 3):
            result['rejected'].append(dict(body_index=i, reason='source_frame_not_reconfirmed'))
            continue
        result['source_bodies'].append(dict(body, body_index=i))
    bodies=result['source_bodies']
    # A containing rectangle may be a circuit compartment. Defer ownership on
    # it without disqualifying every independent device inside the page frame.
    # If the same word could belong to both, defer that word as well.
    containers={b['body_index'] for b in bodies for q in bodies
                if b is not q and _inside(q['bbox'],b['bbox'])}
    jobs=[]; work=[]
    for word in texts:
        token=word.get('text'); score=word.get('score')
        if (not isinstance(token,str) or not _reference_role(token.strip())
                or type(score) not in (int,float) or not math.isfinite(score) or not .9 <= score <= 1):
            continue
        measured=complete_caption_neighbourhood(rgb, word)
        if measured is None:
            result['rejected'].append(dict(text=token,reason='complete_source_word_not_observed'))
            continue
        eligible=[b['body_index'] for b in bodies if reference_owner(b, measured,strict_projection=strict_projection)]
        if not eligible:
            continue
        if any(r['word']['bbox']==measured['bbox'] for r in work):
            continue
        if len(work) >= max_words:
            result['rejected'].append(dict(reason='word_budget'))
            continue
        views=reference_views(rgb, measured)
        if views is None:
            result['rejected'].append(dict(text=token,reason='source_view_not_confirmed'))
            continue
        work.append(dict(word=measured, candidates=eligible, offset=len(jobs)))
        jobs.extend(views)
    if not callable(reader) or not jobs:
        result['unresolved']=[dict(body_index=b['body_index'],reason='source_reader_unavailable' if not callable(reader)
                                  else 'no_eligible_reference') for b in bodies]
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
    result['views']=len(jobs); confirmed=[]
    for row in work:
        reading=reads[row['offset']:row['offset']+2]; word=row['word']
        record=dict(source_word=word,readings=reading,candidates=row['candidates'],confirmed=False)
        result['observations'].append(record)
        if not _agree(reading,.99) or reading[0]['text'].strip()!=word['text'].strip():
            continue
        record['confirmed']=True
        confirmed.append(record)
    counts=Counter(r['readings'][0]['text'].strip() for r in confirmed)
    graph={}
    for i,r in enumerate(confirmed):
        token=r['readings'][0]['text'].strip()
        if counts[token]!=1:
            r['reason']='repeated_reference'; continue
        # A candidate nested frame cannot simply be deleted from a word's
        # alternatives: that could force a wrong owner on the remaining frame.
        if any(j in containers for j in r['candidates']):
            r['reason']='nested_frame_ownership'; continue
        graph[str(i)]=[str(j) for j in r['candidates']]
    assignment=forced_owners(graph,max_words=max_words)
    result['assignment']=assignment
    for wi,bi in assignment['forced'].items():
        evidence=confirmed[int(wi)]
        result['ownership'].append(dict(body_index=int(bi),reference=evidence['readings'][0]['text'].strip(),
                                       evidence=evidence, category=None, pins=[],
                                       electrical_contacts_authorized=False))
    owned={r['body_index'] for r in result['ownership']}
    result['unresolved']=[dict(body_index=b['body_index'], reason='nested_frame_ownership' if b['body_index'] in containers
                              else 'reference_not_forced') for b in bodies if b['body_index'] not in owned]
    return result
