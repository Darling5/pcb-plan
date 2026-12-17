"""Atomic source-word updates of pin IDs/names, preserving geometry and nets."""
from collections import Counter
import copy
import re

from .edarace_bridge import parse_hypergraph,split_ref
from .visible_ic_pins import NUMBER,LABEL


def independent_transactions(proposals):
    """Keep identity cycles together without coupling unrelated observations."""
    remaining=list(proposals);groups=[]
    while remaining:
        group=[remaining.pop(0)];nodes={(group[0]['component'],s) for s in (group[0]['old'],group[0]['number'])}
        while True:
            linked=[p for p in remaining if nodes&{(p['component'],s) for s in (p['old'],p['number'])}]
            if not linked:break
            for p in linked:
                remaining.remove(p);group.append(p);nodes.update((p['component'],s) for s in (p['old'],p['number']))
        groups.append(group)
    return groups


def apply_terminal_words(output,proposals):
    if not proposals:return output,None
    sources=[(p['component'],p['old']) for p in proposals];targets=[(p['component'],p['number']) for p in proposals]
    if len(set(sources))!=len(sources) or len(set(targets))!=len(targets):return output,'competing_terminal_words'
    source_set=set(sources);members={nid:parse_hypergraph(net['hyperGraph'],output['components']) for nid,net in output['nets'].items()}
    counts=Counter(split_ref(ref,output['components']) for refs in members.values() for ref in refs)
    for p in proposals:
        cid,old,new=p['component'],p['old'],p['number'];name=p['observed_name'];pins=output['pins'].get(cid,{})
        if not isinstance(old,str) or re.fullmatch(r'[A-Za-z0-9]+',old) is None or not isinstance(new,str) or NUMBER.fullmatch(new) is None:
            return output,'invalid_terminal_identity'
        if not isinstance(name,str) or not 1<=len(name)<=128 or LABEL.fullmatch(name) is None:return output,'invalid_terminal_name'
        if 'pin_'+old not in pins or pins['pin_'+old]!=p['pin_snapshot']:return output,'stale_pin_snapshot'
        if old!=new:
            if counts[cid,old]!=1:return output,'ambiguous_source_membership'
            if 'pin_'+new in pins and (cid,new) not in source_set:return output,'occupied_target_identity'
            if counts[cid,new] and (cid,new) not in source_set:return output,'occupied_target_reference'
        elif counts[cid,old]>1:return output,'ambiguous_source_membership'
    result=copy.deepcopy(output);mapping=dict(zip(sources,targets));moved={}
    for p in proposals:
        pins=result['pins'][p['component']];pin=pins.pop('pin_'+p['old'])
        pin['pinname']=p['observed_name'];moved[p['component'],p['number']]=pin
    for (cid,number),pin in moved.items():result['pins'][cid]['pin_'+number]=pin
    for nid,refs in members.items():
        changed=False;updated=[]
        for ref in refs:
            key=split_ref(ref,output['components']);target=mapping.get(key,key)
            if target!=key:updated.append(target[0]+'.'+target[1]);changed=True
            else:updated.append(ref)
        if changed:result['nets'][nid]['hyperGraph']='('+','.join(updated)+')'
    return result,None
