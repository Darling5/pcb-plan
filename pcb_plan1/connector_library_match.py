"""Choose a verified standard symbol from independently observed pin IDs/points."""
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def load_templates(path):
    path=Path(path);record=json.loads(path.read_text())
    body=(path.parent/'Dualrow_2x12_Mounting.lib').read_bytes()
    if record.get('origin')!='official_component_library' or hashlib.sha256(body).hexdigest()!=record.get('subset_sha256'):
        raise ValueError('Unverified connector reference')
    parsed=[]
    for match in re.finditer(r'^DEF (\S+)[\s\S]*?^ENDDEF',body.decode(),re.M):
        pins=[]
        for line in match[0].splitlines():
            if line.startswith('X '):
                t=line.split();pins.append(dict(number=t[2],name=t[1],position=[float(t[3]),float(t[4])]))
        parsed.append(dict(model=match[1],pins=pins))
    if parsed!=record.get('models') or not 1<=len(parsed)<=64:
        raise ValueError('Connector catalogue inconsistent with reference')
    return parsed


def match_observed_contacts(observed,templates,tolerance=5.):
    if not 3<=len(observed)<=128 or not 0<tolerance<=5 or not 1<=len(templates)<=64:
        raise ValueError('Bounded observed contacts/templates required')
    numbers=[p['number'] for p in observed]
    reject=lambda reason:dict(accepted=False,reason=reason,pins=[],pin_creation_authorized=False)
    if len(numbers)!=len(set(numbers)):return reject('duplicate_observed_number')
    target=np.asarray([p['point'] for p in observed],float)
    if target.shape!=(len(observed),2) or not np.isfinite(target).all():return reject('invalid_observed_points')
    center=target.mean(axis=0);centered=target-center;matches=[]
    for template in templates:
        indexed={p['number']:p for p in template['pins']}
        if len(indexed)!=len(template['pins']) or set(indexed)!=set(numbers):continue
        source=np.asarray([indexed[n]['position'] for n in numbers],float)
        for reflection in (False,True):
            q=source*np.array([-1 if reflection else 1,1])
            for turns in range(4):
                if turns:q=q@np.array([[0,1],[-1,0]])
                qc=q-q.mean(axis=0);denominator=float((qc*qc).sum())
                if denominator==0:continue
                scale=float((qc*centered).sum())/denominator
                if not np.isfinite(scale) or scale<=0:continue
                errors=np.linalg.norm(qc*scale+center-target,axis=1)
                if float(errors.max())<=tolerance:
                    matches.append(dict(model=template['model'],reflection=reflection,turns=turns,
                        max_error=float(errors.max()),pins=[dict(number=p['number'],name=indexed[p['number']]['name'],
                        point=list(p['point'])) for p in observed]))
    if len(matches)!=1:return reject('ambiguous_or_unmatched_library_geometry')
    return dict(accepted=True,**matches[0],pin_creation_authorized=False,
                coordinates_from_image=True,names_from_independent_library=True)

