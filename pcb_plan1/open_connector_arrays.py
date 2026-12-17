"""Image-only open socket arrays; geometry proposals, not components or nets."""
import cv2
import numpy as np
import itertools
import re
import hashlib
from pathlib import Path

from .power import _red_mask


def _reference_choices(text):
    pattern = r'[A-Z]{1,6}[0-9]{1,3}'
    if re.fullmatch(pattern,text):
        return {text}
    positions = [i for i,ch in enumerate(text) if ch in 'O0']
    if not positions or len(positions)>3:
        return set()
    result = set()
    for values in itertools.product('O0',repeat=len(positions)):
        chars=list(text)
        for i,ch in zip(positions,values):chars[i]=ch
        candidate=''.join(chars)
        if re.fullmatch(pattern,candidate):result.add(candidate)
    return result


def identify_array(candidate, views):
    """A printed connector model, cardinality and reference must agree in both poses."""
    if len(views)!=2 or {v['turn'] for v in views}!={1,3}:
        return dict(accepted=False,reason='two_poses_required')
    identities=[]
    for view in views:
        words=[w['text'] for w in view['words'] if w['score']>=.9]
        models=set()
        for word in words:
            match=re.fullmatch(r'Conn_01[x×]([0-9]{2,3})_(Female|Male)',word)
            if match and int(match[1])==len(candidate['contacts']):
                models.add('Conn_01x'+match[1]+'_'+match[2])
        references=set().union(*(_reference_choices(w) for w in words)) if words else set()
        if len(models)!=1 or len(references)!=1:
            return dict(accepted=False,reason='model_count_or_reference_ambiguous')
        identities.append((next(iter(references)),next(iter(models))))
    if identities[0]!=identities[1]:
        return dict(accepted=False,reason='pose_disagreement')
    return dict(accepted=True,reference=identities[0][0],model=identities[0][1],
                contact_count=len(candidate['contacts']),component_creation_authorized=False,
                semantic_roles_used=True,poses_are_not_independent_models=True)


def _fragments(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    fragments = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (12 <= w <= 64 and 3 <= h <= 14 and 2 <= w/h <= 12 and area <= .4*w*h):
            continue
        patch = labels[y:y+h, x:x+w] == index
        choices = []
        for reverse in (False, True):
            p = np.fliplr(patch) if reverse else patch
            row = int(p.sum(axis=1).argmax())
            if p[row].sum() < .7*w or not p[max(0,row-1):row+2, -3:].any():
                continue
            off_axis = p.copy()
            off_axis[max(0,row-1):row+2] = False
            edge = max(6, int(np.ceil(.25*w)))
            if off_axis[:, edge:].sum() > 2 or off_axis[:, :edge].sum() < 3:
                continue
            choices.append(dict(bbox=[int(x),int(y),int(x+w),int(y+h)],
                point=[float(x if reverse else x+w-1),float(y+row)],
                side='left' if reverse else 'right'))
        if len(choices) == 1:
            fragments.append(choices[0])
    return fragments


def array_candidates(rgb, max_arrays=16):
    red = _red_mask(rgb)
    candidates = []
    for vertical in (False, True):
        fragments = _fragments(red.T if vertical else red)
        buckets = []
        for fragment in sorted(fragments, key=lambda r: (r['point'][0],r['point'][1])):
            matches = [bucket for bucket in buckets if bucket[0]['side'] == fragment['side']
                and abs(bucket[0]['point'][0]-fragment['point'][0]) <= 2
                and abs(bucket[0]['bbox'][0]-fragment['bbox'][0]) <= 2]
            if len(matches) == 1:
                matches[0].append(fragment)
            else:
                buckets.append([fragment])
        for bucket in buckets:
            runs = []
            for fragment in sorted(bucket, key=lambda r:r['point'][1]):
                if not runs or not 6 <= fragment['point'][1]-runs[-1][-1]['point'][1] <= 48:
                    runs.append([])
                runs[-1].append(fragment)
            for run in runs:
                if len(run) < 3:
                    continue
                gaps = np.diff([r['point'][1] for r in run])
                pitch = float(np.median(gaps))
                if max(abs(gaps-pitch)) > max(2,.15*pitch):
                    continue
                a,b = min(r['bbox'][0] for r in run),min(r['bbox'][1] for r in run)
                c,d = max(r['bbox'][2] for r in run),max(r['bbox'][3] for r in run)
                box, side = [a,b,c,d],run[0]['side']
                if vertical:
                    box = [b,a,d,c]
                    side = 'top' if side == 'left' else 'bottom'
                    run = [dict(bbox=[r['bbox'][1],r['bbox'][0],r['bbox'][3],r['bbox'][2]],
                                point=r['point'][::-1],side=side) for r in run]
                candidates.append(dict(bbox=box,side=side,pitch=pitch,contacts=run,
                                       component_creation_authorized=False))
    if len(candidates) > max_arrays:
        return dict(candidates=[],budget_exceeded=True,observed_arrays=len(candidates))
    return dict(candidates=candidates,budget_exceeded=False,observed_arrays=len(candidates))


def number_crops(rgb, candidate):
    """Return red-only, upright digit windows; never derive a number from row order."""
    turn = {'right':0,'top':3,'left':2,'bottom':1}[candidate['side']]
    height,width = rgb.shape[:2]
    def rotate(point):
        x,y=point;w,h=width,height
        for _ in range(turn):
            x,y=y,w-1-x;w,h=h,w
        return x,y
    image=np.ascontiguousarray(np.rot90(rgb,turn))
    crops=[]
    for contact in candidate['contacts']:
        x,y=rotate(contact['point'])
        a,b,c,d=contact['bbox'];corners=[rotate([a,b]),rotate([c-1,d-1])]
        left=min(p[0] for p in corners);right=max(p[0] for p in corners)+1
        bounds=[max(0,int(np.ceil(max(left+.3*(right-left),x-32)))),
                max(0,int(np.floor(y-.85*candidate['pitch']))),
                min(image.shape[1],int(np.ceil(x-1))),
                min(image.shape[0],int(np.ceil(y-1)))]
        a,b,c,d=bounds
        if a>=c or b>=d:
            crops.append(None);continue
        patch=image[b:d,a:c].copy();mask=_red_mask(patch)
        if not mask.any():
            crops.append(None);continue
        patch[~mask]=255
        patch=cv2.copyMakeBorder(patch,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
        crops.append(patch)
    return crops


def read_array_numbers(rgb, candidate, engine):
    """Require literal two-view digit agreement and globally unique observed IDs."""
    crops=number_crops(rgb,candidate)
    if len(crops)>128:
        return dict(accepted=[],rejected=[],reason='number_budget_exceeded')
    state={k:getattr(engine,k) for k in ('use_det','use_cls','use_rec')}
    accepted,rejected=[],[]
    try:
        for index,(contact,crop) in enumerate(zip(candidate['contacts'],crops)):
            readings=[]
            if crop is not None:
                for mode in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):
                    view=cv2.resize(crop,None,fx=4,fy=4,interpolation=mode)
                    result=engine(cv2.cvtColor(view,cv2.COLOR_RGB2BGR),
                                  use_det=False,use_cls=False,use_rec=True)
                    words,scores=getattr(result,'txts',None),getattr(result,'scores',None)
                    readings.append(dict(text=str(words[0]),score=float(scores[0]))
                        if words is not None and scores is not None and len(words)==len(scores)==1 else None)
            good=(len(readings)==2 and all(r and np.isfinite(r['score']) and .9<=r['score']<=1
                 and re.fullmatch(r'[0-9]{1,3}',r['text']) for r in readings)
                 and readings[0]['text']==readings[1]['text']
                 and 1<=int(readings[0]['text'])<=len(crops))
            row=dict(contact_index=index,point=contact['point'],readings=readings)
            if good:
                row['number']=readings[0]['text'];accepted.append(row)
            else:
                rejected.append(row)
    finally:
        engine.update_params(**state)
    numbers=[r['number'] for r in accepted]
    if len(numbers)!=len(set(numbers)):
        return dict(accepted=[],rejected=accepted+rejected,reason='duplicate_number_evidence')
    return dict(accepted=accepted,rejected=rejected,reason='observed_numbers_only',
                pin_creation_authorized=False)


def library_named_contacts(identity, numbers, library, reference_file):
    """Use independent symbol-library names, never its drawing coordinates."""
    reject=lambda reason:dict(accepted=False,reason=reason,pins=[],pin_creation_authorized=False)
    if (identity.get('accepted') is not True or library.get('origin')!='official_component_library'
            or identity.get('model')!=library.get('model')):
        return reject('library_model_mismatch')
    path=Path(reference_file)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=library.get('subset_sha256'):
        return reject('library_reference_changed')
    rows=[line.split() for line in path.read_text().splitlines()]
    definitions=[row[1] for row in rows if len(row)>1 and row[0]=='DEF']
    pin_rows=[row for row in rows if len(row)>2 and row[0]=='X']
    names={row[2]:row[1] for row in pin_rows}
    if definitions!=[identity['model']] or len(names)!=len(pin_rows) or names!=library.get('pins'):
        return reject('library_pin_table_inconsistent')
    accepted=numbers.get('accepted',[])
    observed=[p['number'] for p in accepted]
    if (numbers.get('rejected') or len(observed)!=len(set(observed)) or set(observed)!=set(names)
            or len(observed)!=identity['contact_count']):
        return reject('incomplete_or_conflicting_number_coverage')
    pins=[dict(number=row['number'],name=names[row['number']],point=list(row['point'])) for row in accepted]
    return dict(accepted=True,pins=pins,pin_creation_authorized=False,
                names_from_library=True,coordinates_from_image=True)
