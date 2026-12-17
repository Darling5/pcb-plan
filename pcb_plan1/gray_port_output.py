"""Resolve enclosed signal labels against final measured pin positions."""
import copy
from collections import defaultdict

from .edarace_bridge import parse_hypergraph
from .gray_label_attachments import attach
from .power import is_power_network_label


def merge_verified_label_groups(output,groups):
    """Union verified named-signal nets without changing physical geometry."""
    keys=list(output['nets']);members=[];owners=defaultdict(list)
    for index,key in enumerate(keys):
        refs=parse_hypergraph(output['nets'][key]['hyperGraph'],output['components'])
        members.append(refs)
        for ref in set(refs):owners[ref].append(index)
    parents=list(range(len(keys)))
    def find(index):
        while parents[index]!=index:
            parents[index]=parents[parents[index]];index=parents[index]
        return index
    rejected=[];accepted=[]
    for label,refs in groups.items():
        if is_power_network_label(label):
            rejected.append(dict(label=label,reason='power_scope_is_local'));continue
        if len(set(refs))<2:continue
        if any(len(owners.get(ref,[]))!=1 for ref in refs):
            rejected.append(dict(label=label,reason='missing_or_ambiguous_existing_net_owner'));continue
        indices=sorted({owners[ref][0] for ref in refs})
        for index in indices[1:]:
            a,b=find(indices[0]),find(index)
            if a!=b:parents[max(a,b)]=min(a,b)
        accepted.append(dict(label=label,members=sorted(set(refs)),nets=[keys[i] for i in indices]))
    buckets=defaultdict(list)
    for index in range(len(keys)):buckets[find(index)].append(index)
    merged=[bucket for bucket in buckets.values() if len(bucket)>1]
    if not merged:return output,dict(accepted=accepted,rejected=rejected,merged=[])
    result=copy.deepcopy(output)
    for bucket in merged:
        first=keys[bucket[0]];refs=set();edges={}
        for index in bucket:
            key=keys[index];refs.update(members[index])
            for eid,edge in output['nets'][key]['edges'].items():
                candidate=eid;suffix=len(edges)+1
                while candidate in edges:candidate='edge_'+str(suffix);suffix+=1
                edges[candidate]=copy.deepcopy(edge)
            if key!=first:del result['nets'][key]
        result['nets'][first]['hyperGraph']='('+','.join(sorted(refs))+')'
        result['nets'][first]['edges']=edges
    return result,dict(accepted=accepted,rejected=rejected,merged=[[keys[i] for i in b] for b in merged])


def apply_measured_gray_ports(output,rows,observation,rgb,perception,ocr,topology,y_origin):
    """Final contacts precede named-net union and port entity attachment."""
    from .amber_ports import recover_amber_ports
    pins=[dict(member=cid+'.'+key.removeprefix('pin_'),
               point=[p['point']['x'],y_origin-p['point']['y']])
          for cid,group in output['pins'].items() for key,p in group.items()]
    ownership=attach(rgb,rows,pins,trace_green=True,trace_enclosed_only=True,
                     junctions=perception.get('junctions',[]),power_local=True)
    result,merges=merge_verified_label_groups(output,ownership['groups'])
    result,emission=recover_amber_ports(result,perception,rgb,ocr,topology,y_origin,
        additional_observation=observation,observe_original=False)
    aliases=defaultdict(list)
    observed_names={p['label'] for p in observation.get('proposals',[])}
    for cid,c in result['components'].items():
        group=result['pins'].get(cid,{})
        if (c.get('type') in {'net_input','net_output','net_short','net_bidirection'}
                and c.get('value') in observed_names and len(group)==1):
            aliases[c['value']].append(cid+'.'+next(iter(group)).removeprefix('pin_'))
    result,alias_merges=merge_verified_label_groups(result,aliases)
    return result,dict(final_contact_ownership=ownership,logical_merges=merges,
                       port_emission=emission,port_alias_merges=alias_merges)
