"""Image-observed socket arrays with independently verified library names."""
import copy
import json
from pathlib import Path
import cv2
import numpy as np

from .open_connector_arrays import array_candidates,identify_array,read_array_numbers,library_named_contacts


def recover_named_sockets(detections,rgb,ocr,library_path):
    library_path=Path(library_path);library=json.loads(library_path.read_text())
    reference=library_path.parent/'Connector_01x22_Female.lib'
    report=dict(added=[],rejected=[],transaction_aborted=False,pin_names_verified=False)
    proposals=[]
    observed=array_candidates(rgb)
    if observed['budget_exceeded']:
        report['budget_exceeded']=True
        return detections,report
    try:
        for candidate in observed['candidates']:
            a,b,c,d=candidate['bbox'];side=candidate['side']
            window={'right':[a-90,b-20,a-4,d+20],'left':[c+4,b-20,c+90,d+20],
                    'top':[a-20,d+4,c+20,d+90],'bottom':[a-20,b-90,c+20,b-4]}[side]
            # x bounds use width, y bounds use height.
            x1,x2=max(0,window[0]),min(rgb.shape[1],window[2])
            y1,y2=max(0,window[1]),min(rgb.shape[0],window[3])
            if x1>=x2 or y1>=y2:continue
            patch=rgb[y1:y2,x1:x2]
            views=[dict(turn=t,words=ocr._read(cv2.resize(np.rot90(patch,t).copy(),None,
                                                        fx=3,fy=3,interpolation=cv2.INTER_CUBIC))) for t in (1,3)]
            identity=identify_array(candidate,views)
            if not identity['accepted']:continue
            if identity['model']!=library.get('model'):continue
            cid=identity['reference']
            if cid in {d['designator'] for d in detections} or cid in {d['designator'] for d in proposals}:
                report['rejected'].append(dict(reference=cid,reason='existing_identity'));continue
            numbers=read_array_numbers(rgb,candidate,ocr.engine)
            named=library_named_contacts(identity,numbers,library,reference)
            if not named['accepted']:
                report['rejected'].append(dict(reference=cid,reason=named['reason']));continue
            box=list(candidate['bbox'])
            proposals.append(dict(designator=cid,type='box',name=identity['model'],value=None,
                bbox=box,centre=[(a+c)/2,(b+d)/2],orientation='box',score=.9,
                text_anchor=dict(text=cid,bbox=[x1,y1,x2,y2],score=.9),
                pins=named['pins'],open_socket_library_evidence=True,open_socket_side=side))
    except Exception as error:
        report.update(transaction_aborted=True,error_type=type(error).__name__)
        return detections,report
    report['added']=[p['designator'] for p in proposals]
    report['pin_names_verified']=bool(proposals)
    return copy.deepcopy(detections)+proposals,report
