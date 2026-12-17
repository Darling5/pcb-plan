"""Reference-free image capacitor inventory with separate geometry roles.

A plate rectangle is not a wire-clearing rectangle. Complete observed stems
supply the symbol extent; contacts remain measured pixels. Internal IDs never
stand in for printed component references.
"""
import copy
import hashlib
from collections import Counter
import numpy as np
from .observed_passive_contacts import observe_capacitor_contacts


def observe_capacitor_inventory(rgb,*,max_primitives=128,complete_plate_gap_bounds=False):
    if type(max_primitives) is not int or not 1<=max_primitives<=128:
        raise ValueError('Bounded capacitor primitive inventory required')
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('RGB uint8 image required')
    report=dict(primitives=[],rejected=[],budget_exceeded=False,
                image_shape=list(rgb.shape),image_pixels_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
                reference_assignment_authorized=False,network_mutation_authorized=False)
    pixels=rgb.astype(np.int16);models=[]
    for channel in range(3):
        others=[i for i in range(3) if i!=channel]
        mask=(pixels[:,:,channel]>np.max(pixels[:,:,others],axis=2)+25)&(pixels[:,:,channel]>90)
        found=observe_capacitor_contacts(rgb,mask,allow_inward_axial_pixel=True,
                                        complete_plate_gap_bounds=complete_plate_gap_bounds)
        for model in found:model['ink_channel']=channel
        models.extend(found)
        if len(models)>max_primitives:
            report.update(budget_exceeded=True)
            report['rejected'].append(dict(reason='primitive_inventory_budget'))
            return report
    claims=Counter((m['ink_channel'],stem['label']) for m in models for stem in m['stem_evidence'])
    for model in sorted(models,key=lambda m:(m['body_bbox'][1],m['body_bbox'][0])):
        if any(claims[(model['ink_channel'],s['label'])]!=1 for s in model['stem_evidence']):
            report['rejected'].append(dict(body_bbox=model['body_bbox'],reason='shared_observed_plate_component'))
            continue
        stems=model['stem_evidence'];boxes=[s['component_bbox'] for s in stems]
        # component_bbox describes inclusive raster extrema. The footprint is
        # half-open, matching normal image crop coordinates.
        footprint=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                   max(b[2] for b in boxes)+1,max(b[3] for b in boxes)+1]
        if any(not footprint[0]<=x<footprint[2] or not footprint[1]<=y<footprint[3]
               for x,y in model['contacts']):
            report['rejected'].append(dict(body_bbox=model['body_bbox'],reason='contact_outside_observed_symbol'))
            continue
        a,b,c,d=map(int,footprint)
        report['primitives'].append(dict(primitive_id='capacitor_'+str(len(report['primitives'])).zfill(4),
            plate_bbox=list(model['body_bbox']),symbol_ink_bbox=footprint,
            orientation=model['orientation'],contacts=copy.deepcopy(model['contacts']),
            image_model=copy.deepcopy(model),crop_pixels_sha256=hashlib.sha256(rgb[b:d,a:c].tobytes()).hexdigest()))
    return report


def build_capacitor_detections(inventory,layout,texts,rgb):
    """Build observed bodies without using old blob records or inventing values.

    Parameter fields remain unresolved for the ordinary text-binding stage.
    This creates perception records, never a competition prediction or net.
    """
    from .segment import split_designator,classify_designator,synthesize_passive_pins
    rgb=np.asarray(rgb)
    if (rgb.dtype!=np.uint8 or list(rgb.shape)!=inventory.get('image_shape') or
            inventory.get('image_pixels_sha256')!=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()):
        raise ValueError('Capacitor inventory image changed')
    result=[];report=dict(created=[],rejected=[],parameter_binding_complete=False)
    proposals=layout.get('proposals',[])
    refs=Counter(p['reference'] for p in proposals);owners=Counter(p['model'] for p in proposals)
    for proposal in proposals:
        ref=proposal['reference'];index=proposal['model'];text_index=proposal['text_index']
        if refs[ref]!=1 or owners[index]!=1:
            report['rejected'].append(dict(reference=ref,reason='nonexclusive_literal_or_body'));continue
        if type(index) is not int or not 0<=index<len(inventory['primitives']):
            raise ValueError('Unknown image primitive')
        primitive=inventory['primitives'][index]
        if (primitive['plate_bbox']!=proposal['body_bbox'] or primitive['contacts']!=proposal['contacts']
                or primitive['orientation']!=proposal['orientation']):
            raise ValueError('Layout proposal differs from observed primitive')
        if type(text_index) is not int or not 0<=text_index<len(texts):
            raise ValueError('Unknown reference span')
        anchor=texts[text_index]
        if (classify_designator(ref)!='c' or split_designator(anchor.get('text'))[0]!=ref
                or anchor.get('text')!=proposal.get('raw_text') or anchor.get('bbox')!=proposal.get('text_bbox')
                or anchor.get('score')!=proposal.get('text_score')):
            raise ValueError('Literal reference span changed')
        box=list(primitive['symbol_ink_bbox']);a,b,c,d=map(int,box)
        if primitive['crop_pixels_sha256']!=hashlib.sha256(rgb[b:d,a:c].tobytes()).hexdigest():
            raise ValueError('Observed primitive pixels changed')
        model=primitive['image_model'];orientation=primitive['orientation'];axis=1 if orientation=='v' else 0
        pins=synthesize_passive_pins(model['center'],orientation,'c',offset=1)
        contacts=sorted(primitive['contacts'],key=lambda p:p[axis],
                        reverse=pins[0]['point'][axis]>pins[1]['point'][axis])
        for pin,point in zip(pins,contacts):pin['point']=list(point)
        # The full symbol includes its leads. Erasing that extent removes the
        # adjoining conductor after padding; only the plates obstruct tracing.
        result.append(dict(designator=ref,type='c',bbox=box,output_bbox=list(box),
            wire_bbox=list(primitive['plate_bbox']),
            centre=list(model['center']),orientation=orientation,pins=pins,
            text_anchor=copy.deepcopy(anchor),name=None,value=None,score=float(anchor['score']),
            visible_passive_pins=True,observed_passive_contacts=copy.deepcopy(model),
            reference_evidence='image_primitive_and_consistent_page_layout',
            primitive_evidence=dict(primitive_id=primitive['primitive_id'],
                plate_bbox=list(primitive['plate_bbox']),symbol_ink_bbox=list(box),
                crop_pixels_sha256=primitive['crop_pixels_sha256'])))
        report['created'].append(ref)
    return result,report
