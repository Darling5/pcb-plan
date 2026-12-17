"""Join existing nets only through complete passive terminals and raw paths."""
import copy
import math
from collections import Counter,defaultdict
import numpy as np
from .capacitor_primitive_inventory import observe_capacitor_inventory
from .green_wire_supplement import measured_resistor_anchors
from .green_wire_layer import green_wire_mask
from .passive_pair_paths import propose_pair_paths
from .edarace_bridge import parse_hypergraph
from .segment import ink_mask
from .short_wire_review import raw_colour_connected,collinear_coverage
from .topology import project
from .partial_pin_review import lead_slots
from .power import _red_mask
from .direct_contact_review import red_lead_to_body
from .colour_role_wires import raster_slot_match


def capacitor_anchors(output,rgb,boxes,green):
    inventory=observe_capacitor_inventory(rgb,complete_plate_gap_bounds=True)
    if inventory['budget_exceeded']:return {}
    models=inventory['primitives'];matches={}
    def covers(a,b):
        area=lambda v:max(0,v[2]-v[0])*max(0,v[3]-v[1])
        overlap=[max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
        return min(area(a),area(b))>0 and area(overlap)/min(area(a),area(b))>=.5
    for cid,c in output['components'].items():
        if c['type']=='c':matches[cid]=[i for i,m in enumerate(models) if covers(boxes[cid],m['plate_bbox'])]
    claims=Counter(i for choices in matches.values() for i in choices)
    ink=ink_mask(rgb).astype(bool);blank=np.zeros_like(ink);result={};h,w=green.shape
    for cid,choices in matches.items():
        if len(choices)!=1 or claims[choices[0]]!=1:continue
        m=models[choices[0]];group=output['pins'].get(cid,{})
        if len(group)!=2:continue
        if any(other!=cid and covers(b,m['plate_bbox']) for other,b in boxes.items()):continue
        contacts=m['contacts'];assigned={key:[i for i,q in enumerate(contacts) if math.dist(
            [p['point']['x'],h-p['point']['y']],q)<=3] for key,p in group.items()}
        if any(len(v)!=1 for v in assigned.values()) or len({v[0] for v in assigned.values()})!=2:continue
        axis=0 if m['orientation']=='h' else 1;middle=sum(p[axis] for p in contacts)/2
        for key,indices in assigned.items():
            contact=contacts[indices[0]];direction=-1 if contact[axis]<middle else 1;exits=[]
            for step in (1,2,3):
                for across in (-1,0,1):
                    q=list(map(round,contact));q[axis]+=step*direction;q[1-axis]+=across;x,y=q
                    if 0<=x<w and 0<=y<h and green[y,x] and raw_colour_connected(ink,blank,[contact,q]):exits.append(q)
            if exits:
                q=min(exits,key=lambda q:math.dist(q,contact))
                result[cid+'.'+key.removeprefix('pin_')]=dict(point=list(contact),green_contact=q,body_bbox=m['plate_bbox'])
    return result


def complete_ic_anchors(output,rgb,boxes,green):
    """Own a terminal only through a unique complete lead and its outward ink."""
    red=_red_mask(rgb);ink=ink_mask(rgb).astype(bool);blank=np.zeros_like(ink)
    h,w=green.shape;result={}
    for cid,c in output['components'].items():
        if c['type']!='box':continue
        group=output['pins'].get(cid,{})
        points={key:[p['point']['x'],h-p['point']['y']] for key,p in group.items()}
        slots=lead_slots({'bbox':boxes[cid]},red,require_complete=True)
        for key,p in group.items():
            name=p.get('pinname')
            if not isinstance(name,str) or name.upper().replace(' ','') in {'','NC','N/C','DNC','NO_CONNECT'}:continue
            point=points[key];choices=[s for s in slots if raster_slot_match(point,s)]
            if len(choices)!=1:continue
            slot=choices[0]
            if sum(raster_slot_match(q,slot) for q in points.values())!=1:continue
            if not red_lead_to_body(red,slot['point'],boxes[cid]):continue
            if any(other!=cid and b[0]<=point[0]<=b[2] and b[1]<=point[1]<=b[3]
                   for other,b in boxes.items()):continue
            axis=0 if slot['side'] in {'left','right'} else 1
            direction=-1 if slot['side'] in {'left','top'} else 1
            exits=[]
            for step in range(4):
                for across in (-1,0,1):
                    q=list(map(round,slot['point']));q[axis]+=step*direction;q[1-axis]+=across;x,y=q
                    if 0<=x<w and 0<=y<h and green[y,x] and raw_colour_connected(ink,blank,[slot['point'],q]):exits.append(q)
            if exits:
                q=min(exits,key=lambda q:math.dist(q,slot['point']))
                result[cid+'.'+key.removeprefix('pin_')]=dict(kind='complete_ic_lead',point=slot['point'],
                    green_contact=q,body_bbox=boxes[cid],side=slot['side'])
    return result


def measured_power_arrow_anchors(output,rgb,boxes,green):
    """Existing power terminals with a unique complete arrow and outward ink."""
    from .power_arrow_evidence import arrow_body_candidates
    from .power import raw_voltage_body_contact
    candidates=[]
    for body in arrow_body_candidates(rgb):
        contact=raw_voltage_body_contact(rgb,body)
        if contact is not None:candidates.append((body,contact))
    plans=[];h,w=green.shape
    for cid,c in output['components'].items():
        if c['type']!='v' or not isinstance(c.get('value'),str) or not c['value'].strip():continue
        group=output['pins'].get(cid,{})
        if set(group)!={'pin_1'}:continue
        point=[group['pin_1']['point']['x'],h-group['pin_1']['point']['y']]
        choices=[]
        for i,(body,contact) in enumerate(candidates):
            box=body['bbox']
            if max(abs(a-b) for a,b in zip(box,boxes[cid]))>1 or math.dist(point,contact['point'])>1:continue
            if any(other!=cid and min(box[2],b[2])>max(box[0],b[0]) and
                   min(box[3],b[3])>max(box[1],b[1]) for other,b in boxes.items()):continue
            dx,dy=contact['direction'];x,y=map(round,contact['point']);q=[x+dx,y+dy]
            if 0<=q[0]<w and 0<=q[1]<h and green[q[1],q[0]]:
                choices.append((i,dict(kind='complete_power_arrow',point=point,
                    green_contact=q,body_bbox=box,contact=contact)))
        if len(choices)==1:plans.append((cid,*choices[0]))
    counts=Counter(i for _,i,_ in plans)
    return {cid+'.1':evidence for cid,i,evidence in plans if counts[i]==1}


def join_direct_passive_paths(output,rgb,origin,*,junctions=None,max_changes=16,ic_leads=False,power_arrows=False):
    if type(ic_leads) is not bool:raise ValueError('Complete IC leads require boolean opt-in')
    if type(power_arrows) is not bool:raise ValueError('Complete power arrows require boolean opt-in')
    result=copy.deepcopy(output);report=dict(joins=[],rejected=[])
    if junctions is None:return result,report
    if type(max_changes) is not int or not 0<=max_changes<=32:raise ValueError('Bounded join budget required')
    if origin!=rgb.shape[0]:raise ValueError('Image coordinate origin mismatch')
    boxes={cid:[c['bbox'][0],origin-c['bbox'][3],c['bbox'][2],origin-c['bbox'][1]] for cid,c in output['components'].items()}
    green,_=green_wire_mask(rgb)
    anchors=measured_resistor_anchors(output,rgb,boxes)
    anchors.update(capacitor_anchors(output,rgb,boxes,green))
    if ic_leads:anchors.update(complete_ic_anchors(output,rgb,boxes,green))
    if power_arrows:anchors.update(measured_power_arrow_anchors(output,rgb,boxes,green))
    terminals=[dict(ref=cid+'.'+key.removeprefix('pin_'),point=[p['point']['x'],origin-p['point']['y']])
        for cid,ps in output['pins'].items() for key,p in ps.items()]
    for t in terminals:
        if t['ref'] in anchors:t['point']=anchors[t['ref']]['green_contact']
    proposals=propose_pair_paths(green,terminals,junctions)['proposals']
    owners=defaultdict(list)
    for nid,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],output['components']):owners[ref].append(nid)
    plans=[]
    for p in proposals:
        refs=p['refs']
        if not all(ref in anchors and len(owners[ref])==1 for ref in refs):continue
        if not any(output['components'][ref.rsplit('.',1)[0]]['type'] in {'c','r'} for ref in refs):continue
        nets=[owners[ref][0] for ref in refs]
        if nets[0]==nets[1]:continue
        foreign=False
        for nid,net in output['nets'].items():
            if nid in nets:continue
            for edge in net['edges'].values():
                line=[[q['x'],origin-q['y']] for q in edge]
                if any(project(q,line)[0]<=2 for q in p['path']):foreign=True;break
        if foreign:continue
        path=p['path'];corners=[path[0]]
        for i in range(1,len(path)-1):
            a,b=path[i][0]-path[i-1][0],path[i][1]-path[i-1][1]
            c,d=path[i+1][0]-path[i][0],path[i+1][1]-path[i][1]
            if a*d-b*c!=0:corners.append(path[i])
        corners.append(path[-1])
        existing=[[[q['x'],origin-q['y']] for q in edge] for nid in nets for edge in output['nets'][nid]['edges'].values()]
        deferred=any(anchors[ref].get('kind')=='complete_ic_lead' for ref in refs)
        segments=[];partial=False
        for a,b in zip(corners,corners[1:]):
            # The green vector layer emits IC routes after ownership is joined.
            # Skeleton stair steps are connectivity evidence, not extra wires.
            if deferred:continue
            coverage=collinear_coverage([a,b],existing)
            if 0<coverage<1-1e-9:partial=True;break
            if coverage==0:segments.append([a,b])
        if partial:
            report['rejected'].append(dict(refs=refs,reason='partially_covered_bridge'));continue
        plans.append(dict(refs=refs,nets=nets,path=path,new_segments=segments,geometry_deferred=deferred,
            terminal_evidence={ref:anchors[ref] for ref in refs}))
    if len(plans)>max_changes:report['rejected'].append(dict(reason='budget_exceeded'));return result,report
    claimed=Counter(n for p in plans for n in p['nets'])
    for p in plans:
        if any(claimed[n]!=1 for n in p['nets']):continue
        left,right=p['nets'];target=result['nets'][left];other=result['nets'][right]
        members=list(dict.fromkeys(parse_hypergraph(target['hyperGraph'],output['components'])+parse_hypergraph(other['hyperGraph'],output['components'])))
        target['hyperGraph']='('+','.join(members)+')'
        def append(edge):
            i=1
            while 'edge_'+str(i) in target['edges']:i+=1
            target['edges']['edge_'+str(i)]=copy.deepcopy(edge)
        for edge in other['edges'].values():append(edge)
        for a,b in p['new_segments']:append([dict(x=float(x),y=float(origin-y)) for x,y in [a,b]])
        del result['nets'][right];report['joins'].append(p)
    return result,report
