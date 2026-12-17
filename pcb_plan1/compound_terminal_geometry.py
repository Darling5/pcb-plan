"""Image-only compound body evidence; no edge removal authority."""
import math

import numpy as np

from .capacitor_geometry import find_capacitor_plates
from .ground_geometry import _horizontal_ground_candidates
from .power import _red_mask
from .short_wire_review import raw_colour_connected


def _measured_bar_entry(red, box, axis, direction):
    """Return the facing raw bar boundary, sampled away from its joined stem."""
    from .ground_bar_emission import measured_bars
    groups=measured_bars(red,box)
    if len(groups)!=1:return None
    bars=groups[0]
    if any(abs(a[axis]-b[axis])>.01 for a,b in bars):return None
    bar=min(bars,key=lambda line:direction*line[0][axis])
    q=np.asarray(bar[0])*.75+np.asarray(bar[1])*.25
    cross=1-axis; along=round(q[axis]); fixed=round(q[cross])
    values=[]
    for offset in range(-4,5):
        point=[0,0];point[axis]=along+offset;point[cross]=fixed
        x,y=point
        if not 0<=y<red.shape[0] or not 0<=x<red.shape[1]:return None
        if red[y,x]:values.append(along+offset)
    runs=np.split(np.asarray(values),np.flatnonzero(np.diff(values)>1)+1)
    own=[run for run in runs if along in run]
    if len(own)!=1 or not 1<=len(own[0])<=5:return None
    return int(min(own[0]) if direction>0 else max(own[0]))


def capacitor_ground_models(rgb, *, allow_green=False, observed_mixed_ink=False):
    if not isinstance(allow_green, bool):
        raise ValueError('Green phase observation must be boolean')
    if not isinstance(observed_mixed_ink,bool) or observed_mixed_ink and not allow_green:
        raise ValueError('Observed mixed ink requires green phase observation')
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    observed=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
    grounds = [(box, tip, 1) for box, tip in _horizontal_ground_candidates(red.astype('uint8')*255)]
    grounds += [([b[1], b[0], b[3], b[2]], t[::-1], 0)
                for b, t in _horizontal_ground_candidates(red.T.astype('uint8')*255)]
    models = []
    for plate in find_capacitor_plates(rgb):
        axis = 1 if plate['orientation'] == 'v' else 0
        cross = 1-axis
        centre = plate['centre']
        for box, tip, ground_axis in grounds:
            if ground_axis != axis or abs(tip[cross]-centre[cross]) > 2:
                continue
            ground_centre = [(box[0]+box[2])/2, (box[1]+box[3])/2]
            outward = 1 if tip[axis] > ground_centre[axis] else -1
            bar = list(tip)
            bar[axis] -= 20*outward
            direction = 1 if bar[axis] > centre[axis] else -1
            if direction == outward:
                continue
            face = list(centre)
            face[axis] = plate['bbox'][axis+2 if direction > 0 else axis]
            if not 8 <= math.dist(face, bar) <= 120:
                continue
            start, stop = sorted((round(face[axis])+2*direction, round(bar[axis])-3*direction))
            if observed_mixed_ink:
                entry=_measured_bar_entry(red,box,axis,direction)
                if entry is None:continue
                start,stop=sorted((round(face[axis])+2*direction,entry-direction))
            if stop-start < 4:
                continue
            fixed = round((centre[cross]+tip[cross])/2)
            if fixed < 4 or fixed+5 >= red.shape[1-cross]:
                continue
            narrow_centres, green_positions = [], []
            valid = True
            for along in range(start, stop+1):
                if not 0 <= along < red.shape[1-axis]:
                    valid = False
                    break
                support = observed if observed_mixed_ink else red | green if allow_green else red
                profile = support[along, fixed-4:fixed+5] if axis else support[fixed-4:fixed+5, along]
                colored = green[along, fixed-2:fixed+3] if axis else green[fixed-2:fixed+3, along]
                indices = np.flatnonzero(profile)
                if (not 1 <= len(indices) <= 5 or (np.diff(indices) > 1).any()
                        or indices[0] == 0 or indices[-1] == 8 or (colored.any() and not allow_green)):
                    valid = False
                    break
                narrow_centres.append(float(indices.mean()+fixed-4))
                if colored.any():
                    green_positions.append(along)
            if not valid or max(narrow_centres)-min(narrow_centres) > 1.5:
                continue
            face[cross] = bar[cross] = float(np.median(narrow_centres))
            if not raw_colour_connected(observed if observed_mixed_ink else red,
                                        green if allow_green else np.zeros_like(red), [face, bar]):
                continue
            if green_positions and green_positions != list(range(min(green_positions), max(green_positions)+1)):
                continue
            gap = list(centre)
            x, y = map(round, gap)
            gap_slice = ((slice(y-1, y+2), slice(x-2, x+3)) if axis else
                         (slice(y-2, y+3), slice(x-1, x+2)))
            if red[gap_slice].any() or green[gap_slice].any():
                continue
            models.append(dict(kind='flat_capacitor_direct_ground_geometry',
                               capacitor_body_bbox=plate['bbox'], ground_model_bbox=box,
                               ground_provisional_tip=tip, neck=[face, bar], axis=axis,
                               neck_centres=narrow_centres, inference_authority=False,
                               green_axis_interval=([min(green_positions), max(green_positions)] if green_positions else None),
                               measured_cross_axis=float(np.median(narrow_centres)),
                               limitation='Ground tip is the existing template estimate, not an observed terminal end.'))
    grouped = []
    for model in models:
        aliases = [old for old in grouped if old['capacitor_body_bbox'] == model['capacitor_body_bbox']
                   and max(math.dist(a, b) for a, b in zip(old['neck'], model['neck'])) <= 2]
        if len(aliases) == 1:
            aliases[0]['ground_model_variants'].append(model['ground_model_bbox'])
        else:
            model['ground_model_variants'] = [model['ground_model_bbox']]
            grouped.append(model)
    return grouped


def refine_compact_ground_markers(output,rgb,origin,*,junctions=None):
    """Recover an observed compact contact; never suppress a real green span."""
    import copy
    import cv2
    from collections import Counter
    from .edarace_bridge import parse_hypergraph
    from .topology import project
    result=copy.deepcopy(output);report={'changes':[],'rejected':[]}
    if origin!=rgb.shape[0] or junctions is None:return result,report
    pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    ink=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
    _,labels,stats,_=cv2.connectedComponentsWithStats(green.astype('uint8'))
    boxes={k:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for k,c in output['components'].items()}
    pins={k+'.'+n.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
          for k,g in output['pins'].items() for n,p in g.items()}
    owners={}
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):owners.setdefault(ref,[]).append(nid)
    plans=[]
    for model in capacitor_ground_models(rgb,allow_green=True,observed_mixed_ink=True):
        axis=model['axis'];cross=1-axis;band=model['green_axis_interval']
        if band is None or band[1]-band[0]>4:continue
        face,bar=model['neck'];direction=1 if bar[axis]>face[axis] else -1
        contact=list(bar);contact[axis]=band[1] if direction>0 else band[0]
        x,y=map(round,contact)
        ids=set(np.unique(labels[max(0,y-1):y+2,max(0,x-1):x+2]))-{0}
        if len(ids)!=1:continue
        stat=stats[next(iter(ids))]
        if not (1<=stat[2]<=5 and 1<=stat[3]<=5 and 2<=stat[4]<=25):continue
        b=model['capacitor_body_bbox'];centre=[(b[0]+b[2])/2,(b[1]+b[3])/2]
        caps=[k for k,c in output['components'].items() if c['type']=='c' and len(output['pins'].get(k,{}))==2
              and boxes[k][0]<=centre[0]<=boxes[k][2] and boxes[k][1]<=centre[1]<=boxes[k][3]]
        grounds=[k for k,c in output['components'].items() if c['type']=='gnd' and set(output['pins'].get(k,{}))=={'pin_1'}
                 and any(max(abs(a-b) for a,b in zip(boxes[k],box))<=3 for box in model['ground_model_variants'])]
        if len(caps)!=1 or len(grounds)!=1:continue
        cap,ground=caps[0],grounds[0];gref=ground+'.1'
        refs=[ref for ref,p in pins.items() if ref.startswith(cap+'.') and math.dist(p,contact)<=4]
        if len(refs)!=1:continue
        cref=refs[0]
        if len(owners.get(gref,[]))!=1 or owners.get(cref)!=owners[gref]:continue
        nid=owners[gref][0];net=output['nets'][nid]
        if set(parse_hypergraph(net['hyperGraph'],output['components']))!={cref,gref} or len(net['edges'])!=1:continue
        eid,edge=next(iter(net['edges'].items()));line=[[p['x'],origin-p['y']] for p in edge]
        if len(line)!=2 or math.dist(*line)<8:continue
        if max(abs(p[cross]-model['measured_cross_axis']) for p in line)>2.5:continue
        lo,hi=sorted((face[axis],bar[axis]))
        if any(not lo-3<=p[axis]<=hi+3 for p in line):continue
        if min(math.dist(p,face) for p in line)>3 or min(math.dist(p,pins[gref]) for p in line)>3:continue
        if not raw_colour_connected(ink,np.zeros_like(ink),line):continue
        if any(ref not in {cref,gref} and project(p,line)[0]<=3 for ref,p in pins.items()):continue
        if any(project(j['point'],line)[0]<=3 and
               (j.get('connected') is not True or math.dist(j['point'],contact)>3) for j in junctions):continue
        if any(k not in {cap,ground} and any(b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3] for p in line) for k,b in boxes.items()):continue
        plans.append(dict(net=nid,edge=eid,ground=ground,capacitor=cap,contact=contact,before=pins[gref],model=model))
    counts=Counter(p['ground'] for p in plans)
    if len(plans)>16:return result,{'changes':[],'rejected':['budget']}
    for plan in plans:
        if counts[plan['ground']]!=1:continue
        result['pins'][plan['ground']]['pin_1']['point']={'x':plan['contact'][0],'y':origin-plan['contact'][1]}
        del result['nets'][plan['net']]['edges'][plan['edge']]
        report['changes'].append(plan)
    return result,report


def suppress_compound_ground_stems(output, rgb, origin, *, junctions=()):
    """Suppress only the measured red ground phase; retain the green interval."""
    import copy
    from collections import Counter
    from .edarace_bridge import parse_hypergraph
    from .short_wire_review import colour_support
    from .topology import project, segment_hits

    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if origin != rgb.shape[0]:
        return result, report
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    owners = {}
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners.setdefault(ref, []).append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    plans = []
    for model in capacitor_ground_models(rgb, allow_green=True):
        band, axis = model['green_axis_interval'], model['axis']
        if band is None:
            continue
        cross = 1-axis
        b = model['capacitor_body_bbox']
        centre = [(b[i]+b[i+2])/2 for i in (0, 1)]
        caps = [cid for cid, c in output['components'].items() if c['type'] == 'c'
                and len(output['pins'].get(cid, {})) == 2
                and boxes[cid][0] <= centre[0] <= boxes[cid][2]
                and boxes[cid][1] <= centre[1] <= boxes[cid][3]]
        if len(caps) != 1:
            continue
        cap = caps[0]
        face, bar = model['neck']
        direction = 1 if bar[axis] > face[axis] else -1
        contact = list(bar)
        contact[axis] = band[1] if direction > 0 else band[0]
        cap_contact = list(contact)
        cap_contact[axis] = band[0] if direction > 0 else band[1]
        cap_refs = [ref for ref, p in points.items() if ref.startswith(cap+'.') and math.dist(p, cap_contact) <= 4]
        grounds = [cid for cid, c in output['components'].items() if c['type'] == 'gnd'
                   and set(output['pins'].get(cid, {})) == {'pin_1'}
                   and math.dist(points[cid+'.1'], contact) <= 4
                   and any(b[0] <= (boxes[cid][0]+boxes[cid][2])/2 <= b[2]
                           and b[1] <= (boxes[cid][1]+boxes[cid][3])/2 <= b[3]
                           for b in model['ground_model_variants'])]
        if len(cap_refs) != 1 or len(grounds) != 1:
            continue
        ground, cap_ref = grounds[0], cap_refs[0]
        ground_ref = ground+'.1'
        if len(owners.get(cap_ref, [])) != 1 or owners.get(ground_ref) != owners[cap_ref]:
            continue
        nid = owners[cap_ref][0]
        other_refs = [ref for ref in points if ref.startswith(cap+'.') and ref != cap_ref]
        if any(owners.get(ref) == [nid] for ref in other_refs):
            continue
        for onid, eid, line in edges:
            if onid != nid or math.dist(*line) < 6:
                continue
            if (max(abs(p[cross]-model['measured_cross_axis']) for p in line) > 2.5
                    or min((p[axis]-contact[axis])*direction for p in line) < 1
                    or min(math.dist(p, bar) for p in line) > 3
                    or min(math.dist(p, points[ground_ref]) for p in line) > 3):
                continue
            if any((p[axis]-bar[axis])*direction > 3 for p in line):
                continue
            lo, hi = math.ceil(min(p[axis] for p in line)), math.floor(max(p[axis] for p in line))
            fixed = round(model['measured_cross_axis'])
            strip = green[lo:hi+1, fixed-2:fixed+3] if axis else green[fixed-2:fixed+3, lo:hi+1]
            if (strip.any() or colour_support(red, green, line)['red_support'] < .9
                    or not raw_colour_connected(red, np.zeros_like(red), line)):
                continue
            if (any(ref not in {cap_ref, ground_ref} and project(p, line)[0] <= 2 for ref, p in points.items())
                    or any(project(j['point'], line)[0] <= 2 for j in junctions)
                    or any(cid not in {cap, ground} and any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in line)
                           for cid, b in boxes.items())):
                continue
            protected = False
            for other_net, other_id, other in edges:
                if (other_net, other_id) == (nid, eid):
                    continue
                contacts = [*segment_hits(line, other), *[p for p in other if project(p, line)[0] <= 2]]
                if any(other_net != nid or math.dist(p, contact) > 2 for p in contacts):
                    protected = True
            if not protected:
                plans.append(dict(net=nid, edge=eid, before=line, capacitor=cap, ground=ground,
                                  measured_green_interval=band, model=model))
    counts = Counter((p['net'], p['edge']) for p in plans)
    if len(plans) > 16:
        report['rejected'].append({'reason': 'emission_budget'})
        return result, report
    for plan in plans:
        if counts[(plan['net'], plan['edge'])] != 1:
            continue
        del result['nets'][plan['net']]['edges'][plan['edge']]
        report['changes'].append(plan)
    return result, report
