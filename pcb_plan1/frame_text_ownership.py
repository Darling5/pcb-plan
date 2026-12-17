"""Classify measured frames using pin text before assigning interior words.

No component reference is invented. An accepted frame owns its internal pin
captions, preventing words such as VDD/GND becoming standalone power symbols.
Classification and electrical-contact authorization remain separate decisions.
"""
import copy
import re
from collections import Counter,defaultdict
from .visible_ic_pins import NUMBER,LABEL
from .segment import classify_designator,split_designator
from .frame_caption_detection import detection_proof


def terminal_inventory_from_frames(frames):
    bodies=[]
    for index,frame in enumerate(frames['bodies'],1):
        body=copy.deepcopy(frame)
        body.update(component=f'OBSERVED_FRAME_{index:04d}')
        bodies.append(body)
    return dict(bodies=bodies,slots=sum(len(b['slots']) for d in bodies for b in d['banks']),
                electrical_changes_authorized=False,identities_inferred=False)


def _inside(a,b,margin=0):
    return b[0]+margin<=a[0]<a[2]<=b[2]-margin and b[1]+margin<=a[1]<a[3]<=b[3]-margin


def classify_owned_frames(inventory,review,texts=()):
    result=dict(bodies=[],rejected=[],identities_inferred=False,electrical_changes=False)
    by_body=defaultdict(list)
    for row in review['observations']:by_body[row['component']].append(row)
    for body in inventory['bodies']:
        cid=body['component'];rows=[]
        for r in by_body[cid]:
            number=r['confirmed_number'];name=r['strong_name'];npf=r.get('number_proof');nf=r.get('name_proof')
            if not number or NUMBER.fullmatch(number) is None or not name or LABEL.fullmatch(re.sub(r'\s+','',name)) is None:continue
            if any(not proof or not (proof.get('whole_global_components') is True and proof.get('source_pixels_modified') is False or detection_proof(proof)) for proof in [npf,nf]):continue
            if r['body_bbox']!=body['bbox'] or not _inside(nf['glyph_bounds'],body['bbox']):continue
            rows.append(r)
        counts=Counter(r['confirmed_number'] for r in rows)
        rows=[r for r in rows if counts[r['confirmed_number']]==1]
        faces=Counter(r['side'] for r in rows)
        if len(rows)<4 or sum(n>=2 for n in faces.values())<2 or len({r['strong_name'] for r in rows})<2:
            result['rejected'].append(dict(component=cid,reason='insufficient_paired_pin_captions',pairs=len(rows),faces=dict(faces)));continue
        # A circuit compartment may also have a rectangular border and wires.
        # An independently positioned component reference inside it disproves
        # the claim that every internal word belongs to one device symbol.
        nested=[]
        for text in texts:
            box=text.get('bbox');word=text.get('text','').strip()
            if not box or not _inside(box,body['bbox']):continue
            ref,tail=split_designator(word)
            if not ref or classify_designator(ref) not in {'r','c','l','d','led','switch','mosfet','box'}:continue
            if not any(_inside(box,r['name_proof']['bounds']) or _inside(r['name_proof']['glyph_bounds'],box) for r in rows):nested.append(word)
        if nested:
            result['rejected'].append(dict(component=cid,reason='nested_component_references',references=nested));continue
        result['bodies'].append(dict(copy.deepcopy(body),category='box',classification_basis='paired_external_numbers_internal_functions',
            caption_agreement_score=min(read['score'] for r in rows for read in [*r['number_readings'],*r['name_readings']]),
            observed_pairs=[dict(side=r['side'],number=r['confirmed_number'],name=r['strong_name'],
                                 number_bounds=r['number_proof']['glyph_bounds'],name_bounds=r['name_proof']['glyph_bounds']) for r in rows],
            image_sha256=review['image_sha256'],designator=None,electrical_contacts_authorized=False))
    return result


def partition_interior_texts(texts,classification):
    retained=[];owned=[]
    for index,text in enumerate(texts):
        box=text.get('bbox');owners=[]
        if box:
            owners=[b for b in classification['bodies'] if _inside(box,b['bbox'],b['frame']['stroke_width'])]
        if len(owners)==1:
            owned.append(dict(index=index,component=owners[0]['component'],text=copy.deepcopy(text)))
        else:retained.append(copy.deepcopy(text))
    return retained,dict(owned=owned,retained=len(retained),pixels_modified=False,component_references_inferred=False)


def merge_frame_observations(detections,classification):
    """Retain unlabelled devices and withdraw only wholly internal power nodes.

    Pin observations remain uncommitted here. The measured-bank stage handles
    physical contact authorization later, before wire/graph extraction.
    """
    result=copy.deepcopy(detections)
    report=dict(added=[],existing=[],withdrawn_interior_nodes=[],deferred=[],references_inferred=False)
    refs={d.get('designator') for d in result}
    for body in classification['bodies']:
        box=body['bbox'];stroke=body['frame']['stroke_width']
        nested=[d.get('designator') for d in result if d.get('type') not in {'gnd','v','net_input','net_output'} and _inside(d['bbox'],box,stroke)]
        if nested:
            report['deferred'].append(dict(observation=body['component'],reason='nested_existing_components',references=nested));continue
        def iou(a,b):
            intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
            return intersection/union if union>0 else 0
        owners=[d for d in result if d.get('type')=='box' and iou(d['bbox'],box)>=.8]
        if owners:report['existing'].append(dict(observation=body['component'],references=[d.get('designator') for d in owners]))
        else:
            index=1
            while f'UNRESOLVED_FRAME_{index:04d}' in refs:index+=1
            ref=f'UNRESOLVED_FRAME_{index:04d}';refs.add(ref)
            result.append(dict(designator=ref,type='box',name=None,value=None,bbox=list(box),
                centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],pins=[],score=body['caption_agreement_score'],
                text_anchor=dict(text='',bbox=list(box),score=0.,source='unresolved_measured_frame'),
                measured_frame_evidence=copy.deepcopy(body)))
            report['added'].append(dict(reference=ref,bbox=list(box),observation=body['component'],identity_unresolved=True))
        kept=[]
        for d in result:
            if d.get('type') in {'gnd','v','net_input','net_output'} and _inside(d['bbox'],box,stroke):
                # Boundary contacts and any pin outside the frame are not
                # internal annotations and must remain intact.
                if all(box[0]+stroke<p['point'][0]<box[2]-stroke and box[1]+stroke<p['point'][1]<box[3]-stroke for p in d.get('pins',[])):
                    report['withdrawn_interior_nodes'].append(dict(reference=d.get('designator'),type=d['type'],bbox=list(d['bbox']),owner=body['component']));continue
            kept.append(d)
        result=kept
    return result,report


def seed_unresolved_frame_pins(detections,classification,merge,review,rgb):
    """Authorize only physical red contacts of newly retained anonymous bodies."""
    from .terminal_bank_recovery import commit_bank_pins
    mapping={r['observation']:r['reference'] for r in merge['added']}
    bodies=[dict(copy.deepcopy(b),component=mapping[b['component']])
            for b in classification['bodies'] if b['component'] in mapping]
    proposals=[dict(copy.deepcopy(row),component=mapping[row['component']],
                    number=row['confirmed_number'],identity_basis='two_detected_source_views')
               for row in review['observations'] if row['component'] in mapping]
    return commit_bank_pins(detections,rgb,dict(bodies=bodies),
                            dict(image_sha256=review['image_sha256']),dict(proposals=proposals))
