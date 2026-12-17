"""Read-only short conductor routes from source-verified device contacts.

No nearest-wire assignments, pixel dilation, missing-terminal creation, or
serialized network changes. Green text, bodies, unmarked crossings and weak
endpoint ownership veto an entire candidate region.
"""
import hashlib
import copy
import json
import math
import cv2
import numpy as np
from .circular_terminal_contacts import observe_circular_contacts
from .pin_transition_evidence import observe_pin_colour_transition
from .resistor_contact_geometry import rectangular_resistor_contacts
from .pixel_branch_networks import propose_pixel_networks
from .measured_green_junctions import observe_green_junctions
from .edarace_bridge import parse_hypergraph


def _digest(output):
    return hashlib.sha256(json.dumps(output,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _entry(green, point, side):
    dx,dy={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}[side]
    x,y=map(round,point)
    for k in range(4):
        a,b=x+k*dx,y+k*dy
        if 0<=b<green.shape[0] and 0<=a<green.shape[1] and green[b,a]:
            return [a,b]
    return None


def circular_seed_contacts(output,rgb,origin,stage):
    if origin!=rgb.shape[0] or stage.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest():
        raise ValueError('Device evidence belongs to another source image')
    added={a['reference'] for a in stage['added']};seeds=[]
    for p,m in zip(stage['captions']['proposals'],stage['measured']):
        cid=p['reference']
        if cid not in added or cid not in output['components']:continue
        fresh=observe_circular_contacts(rgb,p['source_enclosure'])['contacts']
        for n in m['numbers']['accepted']:
            key='pin_'+n['number'];pin=output['pins'].get(cid,{}).get(key)
            if pin is None:continue
            point=[pin['point']['x'],origin-pin['point']['y']]
            choices=[c for c in fresh if math.dist(c['position'],point)<=1.5]
            if len(choices)==1 and math.dist(n['position'],point)<=1.5:
                seeds.append(dict(ref=cid+'.'+n['number'],point=point,side=choices[0]['side'],
                                  proof='revalidated_original_circular_lead_contact'))
    return seeds


def _peer_proof(rgb,component,point,box):
    if component['type']=='r':
        a,b,c,d=box;pad=max(c-a,d-b)+12
        left=max(0,math.floor(a-pad));top=max(0,math.floor(b-pad))
        right=min(rgb.shape[1],math.ceil(c+pad));bottom=min(rgb.shape[0],math.ceil(d+pad))
        model=rectangular_resistor_contacts(rgb[top:bottom,left:right],[(a+c)/2-left,(b+d)/2-top],
            [0,0,right-left,bottom-top],observed_body_walls=True)
        if model:
            contacts=[dict(point=[p['point'][0]+left,p['point'][1]+top],
                           green_contact=[p['green_contact'][0]+left,p['green_contact'][1]+top]) for p in model['contacts']]
            matches=[p for p in contacts if math.dist(p['point'],point)<=2]
            if len(matches)==1:
                q=matches[0]['green_contact'];v=np.array(q)-point;axis=int(np.argmax(abs(v)))
                side=('right' if v[0]>0 else 'left') if axis==0 else ('bottom' if v[1]>0 else 'top')
                return dict(point=q,side=side,proof='complete_observed_resistor_contacts')
    proof=observe_pin_colour_transition(rgb,point,box)
    if not proof['accepted']:return None
    dx,dy=proof['outward']
    if max(abs(dx),abs(dy))<.99:return None
    return dict(point=point,side=('right' if dx>0 else 'left') if abs(dx)>.99 else ('bottom' if dy>0 else 'top'),proof=proof)


def observe_short_terminal_paths(output,rgb,origin,seeds,*,texts=(),max_regions=32):
    if origin!=rgb.shape[0] or type(max_regions) is not int or not 1<=max_regions<=64 or len(seeds)>64:
        raise ValueError('Bounded current-image terminal context required')
    pixels=rgb.astype(np.int16)
    green=(pixels[:,:,1]>pixels[:,:,0]+25)&(pixels[:,:,1]>pixels[:,:,2]+25)
    count,labels,stats,_=cv2.connectedComponentsWithStats(green.astype(np.uint8),8)
    pins={cid+'.'+k.removeprefix('pin_'):dict(cid=cid,point=[p['point']['x'],origin-p['point']['y']],name=p['pinname'])
          for cid,group in output['pins'].items() for k,p in group.items()}
    if len(pins)>8192:raise ValueError('Terminal context budget exceeded')
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for cid,c in output['components'].items()}
    owners={ref:[] for ref in pins}
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):
            if ref in owners:owners[ref].append(nid)
    report=dict(regions=[],deferred=[],network_mutation_authorized=False,image_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                prediction_sha256=_digest(output))
    seed_by_region={};seedmap={s['ref']:s for s in seeds}
    for seed in seeds:
        ref=seed['ref']
        if ref not in pins or len(owners[ref])!=1:continue
        net=output['nets'][owners[ref][0]]
        if net['edges'] or parse_hypergraph(net['hyperGraph'],output['components'])!=[ref]:continue
        q=_entry(green,seed['point'],seed['side'])
        if q is not None:seed_by_region.setdefault(int(labels[q[1],q[0]]),[]).append(ref)
    for region,required in sorted(seed_by_region.items()):
        if len(report['regions'])+len(report['deferred'])>=max_regions:break
        x,y,w,h,area=map(int,stats[region]);reason=None
        if max(w,h)>256 or area>4096:reason='region_budget'
        if reason is None and any((green[max(0,int(b)):int(d)+1,max(0,int(a)):int(c)+1]
             & (labels[max(0,int(b)):int(d)+1,max(0,int(a)):int(c)+1]==region)).any()
             for a,b,c,d in boxes.values()):reason='conductor_intersects_existing_body'
        for word in texts if reason is None else ():
            a,b,c,d=map(round,word['bbox']);crop=pixels[max(0,b):d,max(0,a):c];g=green[max(0,b):d,max(0,a):c]
            if not crop.size:continue
            ink=(crop.max(2)-crop.min(2)>25)
            if g.sum()>3 and g.sum()>.5*max(1,int(ink.sum())) and (labels[max(0,b):d,max(0,a):c][g]==region).any():
                reason='green_text_region';break
        local=[];proofs=[]
        if reason is None:
            for ref,p in pins.items():
                px,py=map(round,p['point'])
                ids=set(map(int,labels[max(0,py-1):py+2,max(0,px-1):px+2].ravel()))-{0}
                if region not in ids:continue
                if len(ids)!=1 or len(owners[ref])!=1 or str(p['name']).upper() in {'','NC','N/C','DNC'}:
                    reason='ambiguous_or_unowned_terminal';break
                proof=seedmap.get(ref) or _peer_proof(rgb,output['components'][p['cid']],p['point'],boxes[p['cid']])
                if proof is None:reason='unverified_terminal';break
                entry=_entry(green,proof['point'],proof['side'])
                if entry is None or labels[entry[1],entry[0]]!=region:reason='unverified_conductor_entry';break
                local.append(dict(ref=ref,point=[entry[0]-x+12,entry[1]-y+12],side=proof['side']))
                proofs.append(dict(ref=ref,entry=entry,evidence=proof))
        if reason is None and (len(local)<2 or not set(required)<={t['ref'] for t in local}):reason='insufficient_verified_terminals'
        if reason is None and len({tuple(t['point']) for t in local})!=len(local):reason='shared_terminal_entry'
        raw=np.pad(labels[y:y+h,x:x+w]==region,12)
        if reason is None and any(n['connected'] is False for n in observe_green_junctions(raw)['nodes']):reason='unresolved_crossing'
        if reason:
            report['deferred'].append(dict(region=region,reason=reason));continue
        graph=propose_pixel_networks(raw,local,measured_filled_junctions=True,max_traces=128,max_steps=1024)
        if not graph['complete']:
            report['deferred'].append(dict(region=region,reason='incomplete_pixel_trace',graph=graph));continue
        report['regions'].append(dict(region=region,offset=[x-12,y-12],seed_refs=required,terminals=proofs,graph=graph))
    return report


def _route_lines(region,group):
    lines={};offset=region['offset']
    for trace in region['graph']['traces']:
        if set(trace['physical_members'])!=set(group):continue
        points=[]
        for p in trace.get('supported_prefix',[])+trace['path']:
            q=(p[0]+offset[0],p[1]+offset[1])
            if not points or points[-1]!=q:points.append(q)
        if len(points)<2:continue
        start=points[0];previous=points[1];direction=(previous[0]-start[0],previous[1]-start[1])
        for point in points[2:]+[None]:
            if point is None or (point[0]-previous[0],point[1]-previous[1])!=direction:
                if math.dist(start,previous)>=3:lines[tuple(sorted((start,previous)))]=[list(start),list(previous)]
                start=previous
            if point is not None:
                direction=(point[0]-previous[0],point[1]-previous[1]);previous=point
    # Opposing traces can cover overlapping portions of the same stroke.
    # Union overlap only, then preserve every measured terminal/node cut.
    buckets={};other=[]
    protected=[t['entry'] for t in region['terminals']]
    protected += [[p[0]+offset[0],p[1]+offset[1]] for p in
                  (b['point'] for b in region['graph']['branches'])]
    for a,b in lines.values():
        if a[0]!=b[0] and a[1]!=b[1]:other.append([a,b]);continue
        axis=0 if a[1]==b[1] else 1;fixed=a[1-axis]
        buckets.setdefault((axis,fixed),[]).append(sorted([a[axis],b[axis]]))
    for (axis,fixed),intervals in sorted(buckets.items()):
        merged=[]
        for a,b in sorted(intervals):
            if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
            else:merged.append([a,b])
        for a,b in merged:
            cuts=[a,*sorted({p[axis] for p in protected if p[1-axis]==fixed and a<p[axis]<b}),b]
            for lo,hi in zip(cuts,cuts[1:]):
                if hi-lo<3:continue
                other.append([[lo,fixed],[hi,fixed]] if axis==0 else [[fixed,lo],[fixed,hi]])
    return other


def apply_short_terminal_paths(output,rgb,origin,observation,*,max_changes=16):
    if (origin!=rgb.shape[0] or observation.get('image_sha256')!=hashlib.sha256(rgb.tobytes()).hexdigest()
        or observation.get('prediction_sha256')!=_digest(output)):
        raise ValueError('Short-route evidence is stale')
    if type(max_changes) is not int or not 1<=max_changes<=32:raise ValueError('Bounded route changes required')
    owners={};members={}
    for nid,net in output['nets'].items():
        members[nid]=parse_hypergraph(net['hyperGraph'],output['components'])
        for ref in members[nid]:owners.setdefault(ref,[]).append(nid)
    plans=[];rejected=[]
    for region in observation['regions']:
        for group in region['graph']['physical_groups']:
            if len(group)<2 or not set(group)&set(region['seed_refs']):continue
            if any(len(owners.get(ref,[]))!=1 for ref in group):
                rejected.append('ambiguous_current_owners');continue
            nids=sorted({owners[ref][0] for ref in group})
            established=[n for n in nids if len(members[n])>1 or output['nets'][n]['edges']]
            if len(established)>1:
                rejected.append('multiple_established_networks');continue
            if not region['graph']['complete']:
                rejected.append('incomplete_source_trace');continue
            lines=_route_lines(region,group)
            if not lines:
                rejected.append('no_observed_route_geometry');continue
            plans.append(dict(members=group,nets=nids,target=established[0] if established else nids[0],lines=lines))
    if len(plans)>max_changes:return output,dict(added=[],rejected=['change_budget'])
    # Several independently observed short routes can reach the same existing
    # ground rail. Combine them against the immutable input, rather than
    # applying a second transaction with stale owners or rejecting all routes.
    batches=[]
    for plan in plans:
        linked=[b for b in batches if set(b['nets'])&set(plan['nets'])]
        if not linked:batches.append(copy.deepcopy(plan));continue
        combined=[plan,*linked]
        nids=sorted({n for p in combined for n in p['nets']})
        established=[n for n in nids if len(members[n])>1 or output['nets'][n]['edges']]
        if len(established)>1:return output,dict(added=[],rejected=['multiple_established_networks'])
        for batch in linked:batches.remove(batch)
        batches.append(dict(nets=nids,members=sorted({m for p in combined for m in p['members']}),
            target=established[0] if established else nids[0],lines=[line for p in combined for line in p['lines']]))
    plans=batches
    result=copy.deepcopy(output)
    for plan in plans:
        target=plan['target'];net=result['nets'][target];all_members=set()
        edges={}
        for nid in plan['nets']:
            all_members.update(members[nid])
            for edge in result['nets'][nid]['edges'].values():edges[str(edge)]=copy.deepcopy(edge)
        for line in plan['lines']:
            edge=[dict(x=float(x),y=float(origin-y)) for x,y in line]
            if str(edge) not in edges and str(edge[::-1]) not in edges:edges[str(edge)]=edge
        net['hyperGraph']='('+','.join(sorted(all_members))+')'
        net['edges']={'edge_'+str(i):edge for i,edge in enumerate(edges.values(),1)}
        for nid in plan['nets']:
            if nid!=target:result['nets'].pop(nid)
    return result,dict(added=plans,rejected=rejected)


def restore_short_terminal_paths(output,rgb,origin,stage,*,texts=()):
    seeds=circular_seed_contacts(output,rgb,origin,stage)
    if not seeds:return output,dict(added=[],rejected=[],observation=None)
    if len(seeds)>64:return output,dict(added=[],rejected=['seed_budget'],observation=None)
    observation=observe_short_terminal_paths(output,rgb,origin,seeds,texts=texts)
    result,report=apply_short_terminal_paths(output,rgb,origin,observation)
    report['observation']=observation
    return result,report
