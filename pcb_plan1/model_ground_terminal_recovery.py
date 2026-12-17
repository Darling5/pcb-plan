"""Recover a source-labelled terminal at a withdrawn model/reference conflict.

Only the downward, hollow-triangle case is currently supported. Peer source
transitions calibrate the terminal estimate; this is not an external 5px proof.
No GT, native CAD, filename, cached answer or model-specific pin table is read.
"""
import copy
import math
import re

import cv2
import numpy as np

from .direct_ic_ground_lead_emission import _closed_source_frame
from .passive_terminal_bend_wires import _one_raw_polyline
from .pin_transition_evidence import observe_pin_colour_transition
from .power import _red_mask
from .topology import project, segment_hits


def peer_lead_calibration(output, rgb, origin, host):
    c = output['components'].get(host)
    if c is None or c['type'] != 'box':
        return None
    a,b,d,e = c['bbox']
    box = [a,origin-e,d,origin-b]
    if _closed_source_frame(_red_mask(rgb),box) is None:
        return None
    peers = []
    for key,pin in output['pins'].get(host,{}).items():
        point = [pin['point']['x'],origin-pin['point']['y']]
        if any(math.dist(point,old['point'])<=3 for old in peers):
            continue
        proof = observe_pin_colour_transition(rgb,point,box)
        if not proof['accepted']:
            continue
        face = proof['body_face']
        delta = np.asarray(point)-face
        axis = int(np.argmax(abs(delta)))
        peers.append(dict(pin=key,point=point,face=face,length=math.dist(point,face),
                          side=[axis,1 if delta[axis]>0 else -1]))
    if len(peers)<4 or len({tuple(p['side']) for p in peers})<2:
        return None
    lengths = [p['length'] for p in peers]
    if max(lengths)-min(lengths)>1 or not 8<=min(lengths)<=max(lengths)<=64:
        return None
    return dict(length=float(np.median(lengths)),peers=peers,box=box,
                coordinate_5px_accuracy_proven=False)


def measure_downward_ground(rgb, evidence):
    """Measure undilated outer ink, rather than exporting the inner hole box."""
    red = _red_mask(rgb)
    l,t,r,b = evidence['triangle']['bbox']
    bx,by = evidence['source_base']
    if not (6<=r-l<=100 and 5<=b-t<=100 and 8<=l and r+8<rgb.shape[1]):
        return None
    bars = []
    for y in range(max(0,round(by)-4),min(rgb.shape[0],round(by)+5)):
        indices = np.flatnonzero(red[y,l-6:r+6])+l-6
        runs = np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        for run in runs:
            if len(run)>=r-l and abs(float(np.mean(run))-bx)<=2:
                bars.append((y,int(run[0]),int(run[-1])+1))
    if not bars or len({y for y,_,_ in bars})!=len(bars):
        return None
    ys = [v[0] for v in bars]
    if max(ys)-min(ys)+1!=len(ys) or len(ys)>4:
        return None
    left,right = min(v[1] for v in bars),max(v[2] for v in bars)
    centre = (left+right-1)/2
    if not r-l<=right-left<=2*(r-l):
        return None
    last = max(ys)
    spans = []
    for y in range(max(ys)+1,min(rgb.shape[0]-2,b+9)):
        xs = np.flatnonzero(red[y,left:right])+left
        if not len(xs):
            if red[y:y+3,left:right].any():
                return None
            break
        if abs(float((xs[0]+xs[-1])/2)-centre)>1.5:
            return None
        width = int(xs[-1]-xs[0]+1)
        if spans and width>spans[-1][1]+1:
            return None
        spans.append((y,width));last=y
    else:
        return None
    if len(spans)<3 or spans[-1][1]>3 or last<b-2:
        return None
    # The centre of the independently observed hole must still be empty.
    polygon = np.asarray(evidence['triangle']['polygon'],dtype=float)
    hx,hy = np.rint(polygon.mean(axis=0)).astype(int)
    if red[hy,hx]:
        return None
    pixels = rgb.astype(np.int16)
    green = (pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    for seed,direction in (([left,min(ys)],[-1,0]),([right-1,min(ys)],[1,0]),([centre,last],[0,1])):
        for step in range(3,8):
            x,y = [round(seed[i]+step*direction[i]) for i in (0,1)]
            if not 1<=x<rgb.shape[1]-1 or not 1<=y<rgb.shape[0]-1:
                return None
            if (red|green)[y-1:y+2,x-1:x+2].any():
                return None
    return dict(bbox=[left,min(ys),right,last+1],centre_x=centre,
                base_y=min(ys),source_spans=spans)


def label_views(rgb, evidence, width):
    face = evidence['source_host_face'];base = evidence['source_base']
    margin = max(8,.6*(base[1]-face[1]))
    boxes = dict(left_number=[base[0]-margin,face[1]+2,base[0]-2,base[1]-2],
                 right_number=[base[0]+2,face[1]+2,base[0]+margin,base[1]-2],
                 inside_name=[base[0]-.6*width,face[1]-2.5*width,base[0]+.6*width,face[1]-2])
    views,metadata = [],[]
    for kind,box in boxes.items():
        a,b,c,d = [round(v) for v in box]
        if not 0<=a<c<=rgb.shape[1] or not 0<=b<d<=rgb.shape[0]:
            return [],[]
        crop = rgb[b:d,a:c]
        dark=(crop.max(axis=2)<200).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(dark,connectivity=8)
        # A nearby frame or ground bar can touch the crop boundary. It is not
        # evidence that the otherwise blank label contains a printed glyph.
        ink=sum(int(area) for _,y,_,height,area in stats[1:]
                if y>0 and y+height<crop.shape[0])
        for turn in (0,1,3):
            turned = np.ascontiguousarray(np.rot90(crop,turn))
            for resampling in (cv2.INTER_NEAREST,cv2.INTER_CUBIC):
                views.append(cv2.resize(turned,None,fx=4,fy=4,interpolation=resampling))
                metadata.append(dict(kind=kind,rotation=turn,resampling=resampling,
                                     box=[a,b,c,d],glyph_ink_pixels=ink))
    return views,metadata


def agreed_labels(metadata, readings):
    if not isinstance(readings,list) or len(readings)!=len(metadata):
        return None
    groups = {}
    for m,r in zip(metadata,readings):
        score = r.get('score') if isinstance(r,dict) else None
        if type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1:
            return None
        word = r.get('text')
        if not isinstance(word,str):
            return None
        groups.setdefault((m['kind'],m['rotation']),[]).append((m,r))
    number_groups,name_groups = [],[]
    for (kind,rotation),group in groups.items():
        if len(group)!=2 or min(r['score'] for _,r in group)<.98:
            continue
        words = {r['text'] for _,r in group}
        if len(words)!=1:
            continue
        word = words.pop()
        if kind.endswith('_number') and re.fullmatch(r'[1-9][0-9]{0,2}',word) and group[0][0]['glyph_ink_pixels']>=6:
            number_groups.append((kind,word,rotation))
        elif kind=='inside_name' and word=='GND' and group[0][0]['glyph_ink_pixels']>=12:
            name_groups.append((word,rotation))
    if len({(kind,word) for kind,word,_ in number_groups})!=1 or not name_groups:
        return None
    number = number_groups[0][1]
    # Resampling agreement is correlated; high-confidence disagreement vetoes it.
    for m,r in zip(metadata,readings):
        if r['score']<.98:
            continue
        if m['kind'].endswith('_number') and r['text'] and r['text']!=number:
            return None
        if m['kind']=='inside_name' and r['text'] and r['text']!='GND':
            return None
    return dict(number=number,name='GND',number_groups=number_groups,name_groups=name_groups,
                views_are_not_independent_models=True)


def recover_model_ground_terminals(output,rgb,origin,read_views,*,targets=(),junctions=None,max_changes=4):
    if type(max_changes) is not int or not 0<=max_changes<=8:
        raise ValueError('Bounded visible ground-terminal budget required')
    result = copy.deepcopy(output)
    report = dict(added=[],rejected=[],ocr_views=0)
    if (origin!=rgb.shape[0] or rgb.shape[0]*rgb.shape[1]>16_000_000
            or junctions is None or not callable(read_views) or max_changes==0):
        return result,report
    if not isinstance(targets,(list,tuple)) or len(targets)>max_changes:
        return result,dict(added=[],rejected=[dict(reason='target_budget')],ocr_views=0)
    plans = []
    for target in targets:
        host = target['host'];evidence = target['evidence']
        calibration = peer_lead_calibration(output,rgb,origin,host)
        ground = measure_downward_ground(rgb,evidence)
        if calibration is None or ground is None:
            report['rejected'].append(dict(host=host,reason='incomplete_source_geometry_or_peer_calibration'))
            continue
        face = [ground['centre_x'],calibration['box'][3]]
        point = [face[0],face[1]+calibration['length']]
        base = [point[0],ground['base_y']]
        if not 2<=base[1]-point[1]<=calibration['length'] or not _one_raw_polyline(_red_mask(rgb),[face,point,base]):
            report['rejected'].append(dict(host=host,reason='no_calibrated_shared_red_contact'))
            continue
        stem = [face,base]
        points = [[p['point']['x'],origin-p['point']['y']] for g in output['pins'].values() for p in g.values()]
        protected = any(project(q,stem)[0]<=3 for q in points)
        for j in junctions:
            q=j['point'];q=[q['x'],q['y']] if isinstance(q,dict) else q
            protected |= project(q,stem)[0]<=3
        for net in output['nets'].values():
            for edge in net['edges'].values():
                line=[[q['x'],origin-q['y']] for q in edge]
                protected |= bool(segment_hits(stem,line)) or any(project(q,stem)[0]<=2 for q in line)
        gb=ground['bbox']
        for cid,c in output['components'].items():
            if cid==host:
                continue
            a,b,d,e=c['bbox'];box=[a,origin-e,d,origin-b]
            if min(gb[2],box[2])>max(gb[0],box[0]) and min(gb[3],box[3])>max(gb[1],box[1]):
                protected=True
            corners=[[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]]]
            if (any(box[0]<=p[0]<=box[2] and box[1]<=p[1]<=box[3] for p in stem)
                    or any(segment_hits(stem,[corners[i],corners[(i+1)%4]]) for i in range(4))):
                protected=True
        if protected:
            report['rejected'].append(dict(host=host,reason='existing_terminal_body_wire_or_junction_on_contact'))
            continue
        views,meta = label_views(rgb,evidence,gb[2]-gb[0])
        if not views:
            continue
        try:
            readings=read_views(views)
        except Exception as exc:
            report['rejected'].append(dict(host=host,reason='source_reader_failed',error_type=type(exc).__name__))
            continue
        report['ocr_views']+=len(views)
        labels=agreed_labels(meta,readings)
        if labels is None or 'pin_'+labels['number'] in output['pins'].get(host,{}):
            report['rejected'].append(dict(host=host,reason='unresolved_or_existing_visible_pin'))
            continue
        plans.append(dict(host=host,point=point,ground=ground,calibration=calibration,
                          labels=labels,readings=readings,source_views=meta))
    claims = [(p['host'],p['labels']['number']) for p in plans]
    if len(set(claims))!=len(claims):
        return result,dict(added=[],rejected=[dict(reason='competing_ground_contacts')],ocr_views=report['ocr_views'])
    for p in plans:
        gid = next('∅'+str(i) for i in range(20001,30000) if '∅'+str(i) not in result['components'])
        used = [int(n[4:]) for n in result['nets'] if re.fullmatch(r'NET_[0-9]+',n)]
        nid = 'NET_'+str(max(used,default=0)+1).zfill(4)
        while nid in result['nets']:
            nid += '_1'
        position = dict(x=float(p['point'][0]),y=float(origin-p['point'][1]))
        number=p['labels']['number'];host=p['host'];a,b,c,d=p['ground']['bbox']
        result['components'][gid]=dict(type='gnd',name=None,value=None,bbox=[float(a),float(origin-d),float(c),float(origin-b)])
        result['pins'][gid]={'pin_1':dict(pinname='1',point=copy.deepcopy(position))}
        result['pins'].setdefault(host,{})['pin_'+number]=dict(pinname='GND',point=copy.deepcopy(position))
        result['nets'][nid]=dict(hyperGraph='('+host+'.'+number+','+gid+'.1)',edges={})
        report['added'].append(dict(**p,ground_component=gid,net=nid,coordinate_5px_accuracy_proven=False))
    return result,report
