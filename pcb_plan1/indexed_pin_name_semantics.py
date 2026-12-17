"""Conservative O/0 decoding using indexed names on the same device.

Families are derived from unchanged peer names, not a part/model dictionary.
This cannot resolve arbitrary function words or supply-rail nomenclature.
Only pinname strings may change; IDs, geometry and electrical output survive.
"""
import copy
import re
from collections import defaultdict,Counter

TOKEN=re.compile(r'[A-Za-z][A-Za-z0-9]*')
ANCHOR=re.compile(r'([A-Za-z][A-Za-z0-9]*[A-Za-z]|[A-Za-z])([1-9][0-9]*)')
POWER=re.compile(r'(?:[AD]?VCC|[AD]?VDD|VSS|VEE|GND|VBAT|VREF|VIN|VOUT)',re.I)


def _confusable(a,b):
    return len(a)==len(b) and all(x==y or {x,y}<=set('0Oo') for x,y in zip(a,b))


def propose_index_name_repairs(pins):
    """Propose only uniquely supported indexed-token repairs; no mutation."""
    result=dict(proposals=[],deferred=[])
    if len(pins)>1024:
        result['deferred'].append(dict(reason='pin_budget'));return result
    names={k:p['pinname'] for k,p in pins.items() if isinstance(p,dict) and
           isinstance(p.get('pinname'),str) and 1<=len(p['pinname'])<=128}
    families=defaultdict(list)
    for key,name in names.items():
        for token in TOKEN.finditer(name):
            match=ANCHOR.fullmatch(token[0])
            if not match:continue
            root,index=match.groups()
            if len(root)<2 or POWER.match(root):continue
            families[root,len(index)].append(dict(pin=key,name=name,token=token[0],index=index,
                before=name[:token.start()],after=name[token.end():]))
    families={k:v for k,v in families.items() if len({int(a['index']) for a in v})>=2
              and len({a['pin'] for a in v})>=2}
    for key,name in names.items():
        tokens=list(TOKEN.finditer(name));parts=[];evidence=[];cursor=0;ambiguous=False
        for token in tokens:
            old=token[0];options=defaultdict(list)
            for (root,width),anchors in families.items():
                # A literal numeric interpretation of an independently
                # supported competing prefix remains valid even if its zero
                # padding differs. Do not force a longer prefix into it.
                if old.startswith(root) and old[len(root):].isdigit():
                    options[old].extend(anchors)
                if len(old)!=len(root)+width or not _confusable(old[:len(root)],root):continue
                suffix=old[len(root):]
                if not suffix or any(c not in '0123456789Oo' for c in suffix):continue
                fixed=root+suffix.replace('O','0').replace('o','0')
                if not _confusable(old,fixed):continue
                # Bare alphabetic DO/MDIO are valid function words. A shared
                # BUS suffix has explicit indexed-family meaning; otherwise
                # require surrounding structured tokens for alphabetic words.
                if old.isalpha() and len(tokens)==1 and not root.upper().endswith('BUS'):continue
                if old.isalpha():
                    anchors=[a for a in anchors if a['before']==name[:token.start()] and a['after']==name[token.end():]]
                    if len({int(a['index']) for a in anchors})<2 or len({a['pin'] for a in anchors})<2:continue
                options[fixed].extend(anchors)
            if len(options)>1:
                ambiguous=True;result['deferred'].append(dict(pin=key,name=name,reason='competing_index_families',token=old));break
            fixed=next(iter(options)) if options else old
            parts.extend([name[cursor:token.start()],fixed]);cursor=token.end()
            if fixed!=old:
                evidence.append(dict(old_token=old,new_token=fixed,anchors=options[fixed]))
        if ambiguous or not evidence:continue
        parts.append(name[cursor:]);new=''.join(parts)
        if any(other!=key and value==new for other,value in names.items()):
            result['deferred'].append(dict(pin=key,name=name,reason='canonical_name_already_present'));continue
        result['proposals'].append(dict(pin=key,old=name,new=new,evidence=evidence))
    counts=Counter(p['new'] for p in result['proposals'])
    result['deferred'].extend(dict(pin=p['pin'],name=p['old'],reason='competing_canonical_names')
                              for p in result['proposals'] if counts[p['new']]>1)
    result['proposals']=[p for p in result['proposals'] if counts[p['new']]==1]
    return result


def apply_index_name_semantics(official,*,max_changes=64):
    if type(max_changes) is not int or not 1<=max_changes<=256:raise ValueError('Bounded name repair budget required')
    changes=[];deferred=[]
    for cid,component in official['components'].items():
        if component.get('type')!='box':continue
        review=propose_index_name_repairs(official['pins'].get(cid,{}))
        deferred.extend(dict(component=cid,**d) for d in review['deferred'])
        for proposal in review['proposals']:
            if len(changes)>=max_changes:
                deferred.append(dict(component=cid,pin=proposal['pin'],reason='change_budget'));continue
            changes.append(dict(component=cid,**proposal))
    result=copy.deepcopy(official) if changes else official
    for p in changes:result['pins'][p['component']][p['pin']]['pinname']=p['new']
    return result,dict(changes=changes,deferred=deferred,coordinates_changed=False,ids_changed=False,nets_changed=False,
                       interpretation='same_device_index_family_context_not_new_OCR_reading')
