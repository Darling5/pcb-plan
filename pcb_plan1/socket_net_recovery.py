"""Attach isolated new socket pins to witnessed existing nets; never merge old nets."""
import copy
import math

from .connector_attachment_evidence import inspect_contacts
from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask
from .pixel_wire_trace import skeletonize,trace_contact


def connect_sockets(output,rgb,detections,y_origin):
    targets=[d for d in detections if d.get('open_socket_library_evidence') is True
             and d.get('open_socket_side') in ('left','right','top','bottom')]
    report=dict(joined=[],withheld=[],old_nets_merged=False,transaction_aborted=False)
    if not targets:return output,report
    new_ids={d['designator'] for d in targets}
    members={nid:parse_hypergraph(net['hyperGraph'],output['components']) for nid,net in output['nets'].items()}
    old=copy.deepcopy(output)
    old['components']={c:v for c,v in old['components'].items() if c not in new_ids}
    old['pins']={c:v for c,v in old['pins'].items() if c not in new_ids}
    old['nets']={nid:dict(edges=output['nets'][nid]['edges'],hyperGraph='('+','.join(refs)+')')
                 for nid,group in members.items() if (refs:=[r for r in group if r.rsplit('.',1)[0] not in new_ids])}
    owners={}
    for nid,net in old['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'],old['components']):owners.setdefault(ref,set()).add(nid)
    result=copy.deepcopy(output)
    try:
        raw,_=green_wire_mask(rgb);thin=skeletonize(raw)
        for detection in targets:
            cid=detection['designator'];side=detection['open_socket_side']
            pins=[dict(number=k.removeprefix('pin_'),point=[p['point']['x'],y_origin-p['point']['y']])
                  for k,p in output['pins'].get(cid,{}).items()]
            local=inspect_contacts(old,rgb,pins,side,y_origin)
            for pin,evidence in zip(pins,local['contacts']):
                ref=cid+'.'+pin['number'];source=[nid for nid,group in members.items() if ref in group]
                if len(source)!=1 or members[source[0]]!=[ref] or output['nets'][source[0]]['edges']:
                    report['withheld'].append(dict(ref=ref,reason='not_an_empty_isolated_pin'));continue
                destinations=set(evidence['local_edge_owners']) if evidence['local_owner_witnessed'] else set()
                kind='local_edge_and_terminal'
                if not destinations:
                    trace=trace_contact(thin,raw,pin['point'],side)
                    junction=trace.get('junction')
                    if junction and junction['kind']=='t_endpoint':
                        delta={'left':(-1,0),'right':(1,0),'top':(0,-1),'bottom':(0,1)}[side]
                        probe=dict(number=pin['number'],point=[junction['point'][i]-2*delta[i] for i in (0,1)])
                        at_joint=inspect_contacts(old,rgb,[probe],side,y_origin)['contacts'][0]
                        if at_joint['local_owner_witnessed']:
                            destinations=set(at_joint['local_edge_owners'])
                    if trace['reason']=='endpoint':
                        end=trace['path'][-1];near=[]
                        for ocid,group in old['pins'].items():
                            for key,p in group.items():
                                if math.dist(end,[p['point']['x'],y_origin-p['point']['y']])<=3:
                                    near.append(ocid+'.'+key.removeprefix('pin_'))
                        if len(near)==1:destinations=owners.get(near[0],set())
                    kind='t_endpoint_on_existing_wire' if junction else 'traced_endpoint'
                if len(destinations)!=1:
                    report['withheld'].append(dict(ref=ref,reason='no_unique_existing_owner'));continue
                target=next(iter(destinations))
                previous=parse_hypergraph(result['nets'][target]['hyperGraph'],result['components'])
                result['nets'][target]['hyperGraph']='('+','.join(previous+[ref])+')'
                del result['nets'][source[0]]
                report['joined'].append(dict(ref=ref,net=target,evidence=kind))
    except Exception as error:
        return output,dict(joined=[],withheld=[],old_nets_merged=False,transaction_aborted=True,error_type=type(error).__name__)
    return result,report
