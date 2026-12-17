"""Recover image-proposed LEDs before topology, with source identity evidence."""
import copy
import math

import cv2

from .filled_diode_core import observe_filled_diode
from .symbol_caption_ownership import measure_caption_word,bind_symbol_captions


def recover_image_leds(detections,rgb,bank,read_views,*,max_symbols=32):
    if type(max_symbols) is not int or not 1<=max_symbols<=128:raise ValueError('Bounded LED budget required')
    report=dict(recovered=[],rejected=[],proposals=0,views=0)
    if not callable(read_views):return detections,report
    proposed=bank.led_proposals(rgb);report['proposals']=len(proposed)
    if len(proposed)>max_symbols:
        report['rejected'].append(dict(reason='symbol_budget'));return detections,report
    bodies=[];geometry=[];jobs=[];bounds=[];height,width=rgb.shape[:2]
    for candidate in proposed:
        observed=observe_filled_diode(rgb,candidate['bbox'])
        if observed is None:
            report['rejected'].append(dict(bbox=candidate['bbox'],reason='core_or_terminal_unconfirmed'));continue
        bodies.append(dict(candidate,caption_bbox=observed['body_bbox']));geometry.append(observed)
        a,b,c,d=candidate['bbox'];pad=2*max(c-a,d-b)
        left,top=max(0,math.floor(a-pad)),max(0,math.floor(b-pad));right,bottom=min(width,math.ceil(c+pad)),min(height,math.ceil(d+pad))
        patch=rgb[top:bottom,left:right];gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
        mono=cv2.cvtColor(cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],cv2.COLOR_GRAY2RGB)
        for view in [patch,mono]:
            jobs.append(cv2.resize(view,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC));bounds.append([left,top,right,bottom])
    try:
        readings=read_views(jobs) if jobs else []
        if not isinstance(readings,list) or len(readings)!=len(jobs):raise ValueError('LED caption result count mismatch')
    except (ValueError,TypeError,RuntimeError) as error:
        report['rejected'].append(dict(reason='caption_reader_failure',error_type=type(error).__name__))
        return detections,report
    views=[[],[]];report['views']=len(jobs)
    for i,words in enumerate(readings):
        left,top,right,bottom=bounds[i]
        for word in words:
            a,b,c,d=word['bbox'];mapped=dict(word,bbox=[left+a/3,top+b/3,left+c/3,top+d/3],
                viewport_bbox=[left,top,right,bottom],complete=2<a<c<(right-left)*3-2 and 2<b<d<(bottom-top)*3-2)
            measured=measure_caption_word(rgb,mapped)
            if measured is not None:views[i%2].append(measured)
    ownership=bind_symbol_captions(bodies,views);report['ownership']=ownership
    result=copy.deepcopy(detections)
    for row in ownership['accepted']+ownership['reference_only']:
        cid=row['reference'];existing=[(i,d) for i,d in enumerate(result) if d.get('designator')==cid]
        if len(existing)>1 or existing and existing[0][1]['type'] not in ('d','led'):
            report['rejected'].append(dict(reference=cid,reason='existing_identity_conflict'));continue
        word=row['reference_word']
        if min(word['score'],word['second_reading']['score'])<.95:
            report['rejected'].append(dict(reference=cid,reason='reference_confidence'));continue
        body=bodies[row['body_index']];observed=geometry[row['body_index']]
        old=existing[0][1] if existing else {};pins=[]
        for key,pin in observed['pins'].items():pins.append(dict(number=key.removeprefix('pin_'),name=pin['pinname'],point=list(pin['point'])))
        first,second=[p['point'] for p in pins];axis='v' if abs(first[1]-second[1])>abs(first[0]-second[0]) else 'h'
        item=dict(designator=cid,type='led',name=row['descriptor'] if row['descriptor'] is not None else old.get('name'),
            value=None,bbox=list(observed['body_bbox']),output_bbox=list(body['bbox']),
            centre=[(first[0]+second[0])/2,(first[1]+second[1])/2],orientation=axis,
            score=min(word['score'],word['second_reading']['score']),text_anchor=word,pins=pins,
            visible_passive_pins=True,source_led_evidence=dict(shape=body,caption=row,geometry=observed))
        if existing:result[existing[0][0]]=item
        else:result.append(item)
        report['recovered'].append(dict(reference=cid,previous_type=old.get('type'),descriptor=row['descriptor'],
                                      bbox=list(body['bbox']),pins=pins))
    return result,report
