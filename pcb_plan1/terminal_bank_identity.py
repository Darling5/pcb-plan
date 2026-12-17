"""Read measured terminal cells without using old point positions or GT."""
import math
import hashlib
from collections import Counter

from .terminal_bank_words import label_components,terminal_word_views
from .visible_ic_pins import NUMBER,LABEL


def _agree(readings,threshold):
    if len(readings)!=2 or any(not isinstance(x,dict) or not isinstance(x.get('text'),str)
        or type(x.get('score')) not in (int,float) or not math.isfinite(x['score']) or not threshold<=x['score']<=1 for x in readings):return None
    words=[x['text'].strip() for x in readings]
    return words[0] if words[0] and words[0]==words[1] else None


def propose_bank_pins(rgb,inventory,reader,*,max_cells=256):
    if type(max_cells) is not int or not 1<=max_cells<=1024:raise ValueError('Bounded terminal cell budget required')
    report=dict(proposals=[],observations=[],rejected=[],deferred=[],cells=0,views=0,identities_committed=False,electrical_changes=False)
    report['image_sha256']=hashlib.sha256(rgb.tobytes()).hexdigest()
    if not callable(reader):return report
    if not any(bank['regular'] for body in inventory['bodies'] for bank in body['banks']):return report
    components=label_components(rgb);jobs=[];rows=[]
    for body in inventory['bodies']:
        measured_pitches=[b['pitch'] for b in body['banks'] if b['regular']]
        for bank in body['banks']:
            if not bank['regular']:
                if not measured_pitches:continue
                bank=dict(bank,pitch=min(measured_pitches),crop_pitch_from_sibling_bank=True)
            for slot in bank['slots']:
                if len(rows)>=max_cells:report['deferred'].append(dict(component=body['component'],reason='cell_budget'));continue
                number=terminal_word_views(rgb,body,bank,slot,components,kind='number')
                name=terminal_word_views(rgb,body,bank,slot,components,kind='name')
                if number is None and name is None:continue
                offset=len(jobs)
                if number is not None:jobs.extend(number[0])
                name_offset=len(jobs)
                if name is not None:jobs.extend(name[0])
                rows.append(dict(component=body['component'],body_bbox=body['bbox'],side=bank['side'],point=slot['point'],number_proof=number[1] if number else None,
                                 name_proof=name[1] if name else None,offset=offset,name_offset=name_offset))
    report['cells']=len(rows);report['views']=len(jobs);reads=[]
    try:
        for start in range(0,len(jobs),64):
            chunk=jobs[start:start+64];part=reader(chunk)
            if not isinstance(part,list) or len(part)!=len(chunk):raise ValueError('Terminal cell OCR count mismatch')
            reads.extend(part)
    except (ValueError,TypeError,RuntimeError) as error:
        report['rejected'].append(dict(reason='reader_failure',error_type=type(error).__name__));return report
    candidates=[]
    for row in rows:
        number_reads=reads[row['offset']:row['offset']+2] if row['number_proof'] else [];number=_agree(number_reads,.99)
        name_reads=reads[row['name_offset']:row['name_offset']+2] if row['name_proof'] else []
        name=_agree(name_reads,.9)
        if name is not None and (LABEL.fullmatch(name) is None or len(name)>128):name=None
        report['observations'].append(dict(row,number_readings=number_reads,name_readings=name_reads,
            confirmed_number=number if number is not None and NUMBER.fullmatch(number) else None,
            name=name,strong_name=_agree(name_reads,.99)))
        if number is None or NUMBER.fullmatch(number) is None:continue
        candidates.append(dict(row,number=number,name=name,number_readings=number_reads,name_readings=name_reads))
    counts=Counter((r['component'],r['number']) for r in candidates)
    for row in candidates:
        if counts[row['component'],row['number']]>1:report['rejected'].append(dict(component=row['component'],number=row['number'],reason='duplicate_observed_identity'))
        else:report['proposals'].append(row)
    return report
