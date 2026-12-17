"""Typed image-derived ports for the verified pixel-network inventory."""
import copy
import cv2
from .filled_port_faces import observe_filled_ports


def recover_filled_ports(detections,rgb,ocr,conductor_mask):
    state={k:getattr(ocr.engine,k) for k in ('use_det','use_cls','use_rec')}
    def recognize(view):
        r=ocr.engine(cv2.cvtColor(view,cv2.COLOR_RGB2BGR),use_det=False,use_cls=False,use_rec=True)
        words=getattr(r,'txts',None);scores=getattr(r,'scores',None)
        return dict(text=str(words[0]),score=float(scores[0])) if words is not None and scores is not None and len(words)==len(scores)==1 else None
    try:observation=observe_filled_ports(rgb,conductor_mask,recognize)
    except Exception as error:
        return copy.deepcopy(detections),dict(added=[],rejected=[],transaction_aborted=True,error_type=type(error).__name__)
    finally:ocr.engine.update_params(**state)
    result=copy.deepcopy(detections);report=dict(added=[],rejected=[],observation=observation,aliases_merged=False)
    for row in sorted(observation['proposals'],key=lambda r:(r['bbox'][1],r['bbox'][0])):
        a,b,c,d=row['bbox']
        overlap=any(min(c,(old.get('output_bbox') or old['bbox'])[2])>max(a,(old.get('output_bbox') or old['bbox'])[0]) and
                    min(d,(old.get('output_bbox') or old['bbox'])[3])>max(b,(old.get('output_bbox') or old['bbox'])[1]) for old in result)
        if overlap or conductor_mask[b:d,a:c].any():
            report['rejected'].append(dict(bbox=row['bbox'],reason='competing_body_or_internal_conductor'));continue
        used={x['designator'] for x in result};cid=row['label'];suffix=1
        while cid in used:suffix+=1;cid=row['label']+'_'+str(suffix)
        result.append(dict(designator=cid,name=cid,type=row['type'],value=row['label'],
            bbox=list(row['bbox']),output_bbox=list(row['bbox']),centre=[(a+c)/2,(b+d)/2],
            pins=[dict(number='1',name=row['label'],point=list(row['contact']['point']))],
            visible_passive_pins=True,filled_port_image_evidence=True,observed_port_contact=copy.deepcopy(row)))
        report['added'].append(cid)
    return result,report
