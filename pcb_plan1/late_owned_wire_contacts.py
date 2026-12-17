"""Validate final endpoint proposals against complete lead ownership."""
import copy
import math
from collections import Counter

import numpy as np

from .colour_role_wires import colour_masks, _owned_ic_boundary
from .direct_contact_review import body_end
from .edarace_bridge import split_ref, parse_hypergraph
from .isolated_pin_review import no_connect_cross
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits
from .wire_refinement import refine_wire_endpoints


def trim_late_owned_wire_contacts(output,rgb,origin,*,junctions=None,max_changes=4,
                                  measured_lead_proposals=False,dark_lead_proposals=False):
    result=copy.deepcopy(output);report={'changes':[],'rejected':{}}
    if not isinstance(max_changes,int) or isinstance(max_changes,bool) or not 0<=max_changes<=4:
        raise ValueError('Late endpoint budget must be an integer in [0,4]')
    if not isinstance(measured_lead_proposals,bool):
        raise ValueError('Measured lead proposal mode must be boolean')
    if type(dark_lead_proposals) is not bool:
        raise ValueError('Dark lead proposal mode must be boolean')
    if dark_lead_proposals and not measured_lead_proposals:
        raise ValueError('Dark lead proposals require measured lead proposals')
    if junctions is None or origin!=rgb.shape[0] or max_changes==0:return result,report
    proposed=copy.deepcopy(output)
    if not measured_lead_proposals:
        refine_wire_endpoints(proposed,rgb,origin,component_types={'box'},require_contact_colour=True,
                              preserve_existing_contacts=True,axis_tolerance=1)
    masks=colour_masks(rgb);red,green,_=masks;pixels=rgb.astype(np.int16)
    # Retain observed red/green mixed antialias pixels, never blue text or white.
    ink=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
    blank=np.zeros_like(red)
    dark_red=red
    if dark_lead_proposals:
        dark_red=red|((pixels[:,:,0]>pixels[:,:,1]+25)&
                     (pixels[:,:,0]>pixels[:,:,2]+20)&(pixels[:,:,0]>60))
    ownership_cache={}
    def owned_boundary(nid,point):
        owner=_owned_ic_boundary(output,nid,point,ink,origin,masks)
        if owner is not None:return owner,red,None
        if not dark_lead_proposals:return None,red,None
        key=(nid,tuple(point))
        if key not in ownership_cache:
            from .dark_lead_endpoint_evidence import observe_dark_owned_lead
            ownership_cache[key]=observe_dark_owned_lead(output,rgb,origin,nid,point)
        proof=ownership_cache[key]
        return (proof['owner'],dark_red,proof) if proof['accepted'] else (None,red,None)
    points={cid+'.'+k.removeprefix('pin_'):[p['point']['x'],origin-p['point']['y']]
            for cid,group in output['pins'].items() for k,p in group.items()}
    edges=[(nid,eid,[[p['x'],origin-p['y']] for p in e]) for nid,n in output['nets'].items() for eid,e in n['edges'].items()]
    nodes=[j['point'] if not isinstance(j['point'],dict) else [j['point']['x'],j['point']['y']] for j in junctions]
    if measured_lead_proposals:
        members={nid:parse_hypergraph(net['hyperGraph'],output['components']) for nid,net in output['nets'].items()}
        owner_counts=Counter(ref for refs in members.values() for ref in refs)
        candidates={}
        for nid,refs in members.items():
            current=[]
            for ref in refs:
                resolved=split_ref(ref,output['components'])
                if resolved is None or owner_counts[ref]!=1 or ref not in points:continue
                cid,_=resolved
                if output['components'][cid]['type']!='box':continue
                b=output['components'][cid]['bbox'];pin=points[ref]
                face=body_end(pin,[b[0],origin-b[3],b[2],origin-b[1]])
                if face is not None:current.append((ref,pin,face))
            candidates[nid]=current
        for nid,eid,line in edges:
            horizontal=abs(line[0][1]-line[1][1])<=1
            vertical=abs(line[0][0]-line[1][0])<=1
            if horizontal==vertical:continue
            for index,old in enumerate(line):
                if any(math.dist(old,p)<=2 for p in points.values()):continue
                choices=[]
                for ref,pin,face in candidates[nid]:
                    if math.dist(old,pin)<3:continue
                    cross=1 if horizontal else 0;axis=1-cross;other=line[1-index]
                    if (abs(pin[cross]-old[cross])>2 or abs(pin[axis]-other[axis])<5
                            or (pin[axis]-other[axis])*(old[axis]-other[axis])<=0):continue
                    _,t,nearest=project(old,[face,pin])
                    if not 0<t<1 or math.dist(old,nearest)>1.5:continue
                    if owned_boundary(nid,pin)[0]==ref:
                        choices.append(pin)
                if len(choices)==1:
                    proposed['nets'][nid]['edges'][eid][index]={'x':choices[0][0],'y':origin-choices[0][1]}
    rejected=Counter();plans=[]
    for nid,eid,line in edges:
        candidate=proposed['nets'][nid]['edges'][eid]
        for index,old in enumerate(line):
            new=[candidate[index]['x'],origin-candidate[index]['y']]
            distance=math.dist(old,new)
            if distance<3:continue
            owner,owned_red,dark_proof=owned_boundary(nid,new)
            if owner is None:
                rejected['no_complete_owned_lead']+=1;continue
            cid,_=split_ref(owner,output['components']);b=output['components'][cid]['bbox']
            face=body_end(new,[b[0],origin-b[3],b[2],origin-b[1]])
            if face is None or no_connect_cross(rgb,new,reject_ambiguous=True) is not None:continue
            _,t,nearest=project(old,[face,new])
            if not 0<t<1 or math.dist(old,nearest)>1.5:
                rejected['not_inside_owned_lead']+=1;continue
            inner=[old[k]+(new[k]-old[k])*(distance-2)/distance for k in (0,1)]
            if not raw_colour_connected(owned_red,blank,[old,inner]) or not raw_colour_connected(ink,blank,[old,new]):
                rejected['unproven_raw_removed_interval']+=1;continue
            other=line[1-index];length=math.dist(new,other)
            if length<5:continue
            probe=[new[k]+4*(other[k]-new[k])/length for k in (0,1)]
            x,y=map(round,probe)
            if (not 1<=x<rgb.shape[1]-1 or not 1<=y<rgb.shape[0]-1 or
                    not green[y-1:y+2,x-1:x+2].any() or not raw_colour_connected(ink,blank,[old,probe])):
                rejected['no_continuous_green_outlet']+=1;continue
            removed=[old,new]
            if any(ref!=owner and project(point,removed)[0]<=2 for ref,point in points.items()):
                rejected['competing_pin']+=1;continue
            if any(project(point,removed)[0]<=2 for point in nodes):
                rejected['junction_on_removed_interval']+=1;continue
            if any(segment_hits(removed,other) or any(project(point,removed)[0]<=2 for point in other)
                   for onid,oeid,other in edges if (onid,oeid)!=(nid,eid)):
                rejected['branch_on_removed_interval']+=1;continue
            plans.append(dict(net=nid,edge=eid,end=index,owner=owner,before=old,after=new,body_face=face,
                              **({'dark_owned_lead_proof':dark_proof} if dark_proof else {})))
    if len(plans)>max_changes:
        report['rejected']={'endpoint_budget_exceeded':1};return result,report
    owners=Counter(p['owner'] for p in plans)
    for p in plans:
        if owners[p['owner']]!=1:
            rejected['competing_owner_proposals']+=1;continue
        result['nets'][p['net']]['edges'][p['edge']][p['end']]={'x':p['after'][0],'y':origin-p['after'][1]}
        report['changes'].append(p)
    report['rejected']=dict(rejected)
    return result,report
