"""Keep model-owned capacitor leads out of emitted wire geometry."""
import copy
import math
from collections import Counter, defaultdict
import cv2
import numpy as np

from .capacitor_contact_geometry import capacitor_contact_models
from .edarace_bridge import parse_hypergraph
from .topology import project, segment_hits
from .green_contact_owner import direct_green_wire_owner
from .colour_role_wires import colour_masks, _owned_ic_boundary
from .short_wire_review import raw_colour_connected


def suppress_owned_capacitor_leads(output, rgb, origin, *, junctions=None, max_changes=64,
                                  plate_join_flare=False, terminal_contacts=False,
                                  owned_pin_endpoints=False, shared_passive_terminals=False):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not isinstance(plate_join_flare, bool):
        raise ValueError('Plate join flare mode must be boolean')
    if not isinstance(terminal_contacts, bool):
        raise ValueError('Terminal contact mode must be boolean')
    if type(owned_pin_endpoints) is not bool:
        raise ValueError('Owned pin endpoint mode must be boolean')
    if owned_pin_endpoints and not terminal_contacts:
        raise ValueError('Owned pin endpoints require terminal contact evidence')
    if type(shared_passive_terminals) is not bool:
        raise ValueError('Shared passive terminal mode must be boolean')
    if shared_passive_terminals and not owned_pin_endpoints:
        raise ValueError('Shared passive terminals require owned pin endpoint evidence')
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 512:
        raise ValueError('Lead emission budget must be an integer in [0,512]')
    if junctions is None or origin != rgb.shape[0] or max_changes == 0:
        return result, report
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]] for cid, c in components.items()}
    points = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
              for cid, group in output['pins'].items() for key, p in group.items()}
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], components):
            owners[ref].append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    nodes = [(list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']], j.get('connected')) for j in junctions]
    models = capacitor_contact_models(rgb, allow_plate_join_flare=plate_join_flare)
    if terminal_contacts:
        masks = colour_masks(rgb)
        green = masks[1]
        _, green_labels = cv2.connectedComponents(green.astype(np.uint8), connectivity=8)
        p = rgb.astype(np.int16)
        ink = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2]+25) & (p.max(axis=2)-p.min(axis=2) > 25)
    matches = {}
    for cid, c in components.items():
        if c['type'] != 'c' or len(output['pins'].get(cid, {})) != 2:
            continue
        a, b, d, e = boxes[cid]
        centre = [(a+d)/2, (b+e)/2]
        matches[cid] = [i for i, model in enumerate(models) if
                        model['body_bbox'][0] <= centre[0] <= model['body_bbox'][2] and
                        model['body_bbox'][1] <= centre[1] <= model['body_bbox'][3]]
    claims = Counter(i for values in matches.values() for i in values)
    plans, rejected = [], Counter()
    for cid, choices in matches.items():
        if len(choices) != 1 or claims[choices[0]] != 1:
            continue
        model = models[choices[0]]
        a, b, c, d = model['body_bbox']
        if any(key != cid and min(c, box[2]) > max(a, box[0]) and min(d, box[3]) > max(b, box[1]) for key, box in boxes.items()):
            rejected['competing_body_owner'] += 1
            continue
        refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
        pin_matches = [[i for i, contact in enumerate(model['contacts']) if math.dist(points[ref], contact) <= 4] for ref in refs]
        if any(len(values) != 1 for values in pin_matches) or pin_matches[0] == pin_matches[1] or any(len(owners[ref]) != 1 for ref in refs):
            rejected['unproven_pin_contacts'] += 1
            continue
        for ref, indices in zip(refs, pin_matches):
            index = indices[0]
            body, contact = model['lead_segments'][index]
            if math.dist(body, contact) < 8:
                continue
            nid = owners[ref][0]
            candidates = [(eid, line) for onid, eid, line in edges if onid == nid and min(
                max(math.dist(line[0], body), math.dist(line[1], contact)),
                max(math.dist(line[1], body), math.dist(line[0], contact))) <= 4]
            endpoint_proofs = {}
            if not candidates and owned_pin_endpoints:
                # Both existing pins already uniquely match the two independent
                # model contacts within the original four-pixel constraint.
                # Anchor a wire endpoint to that existing owned pin instead of
                # expanding the model-contact tolerance for a second time.
                pin_point = points[ref]
                for onid, eid, line in edges:
                    if onid != nid: continue
                    matches = [(a,b) for a,b in (line,line[::-1])
                               if math.dist(a,body)<=3 and math.dist(b,pin_point)<=1]
                    if len(matches)!=1: continue
                    if not raw_colour_connected(ink,np.zeros_like(ink),[body,pin_point]):continue
                    a,b=matches[0];candidates.append((eid,line))
                    endpoint_proofs[eid]=dict(kind='body_and_existing_owned_pin',
                        model_contact=contact,existing_pin=pin_point,
                        body_error=math.dist(a,body),pin_error=math.dist(b,pin_point),
                        existing_pin_model_error=math.dist(pin_point,contact))
            if len(candidates) != 1:
                continue
            eid, line = candidates[0]
            guard_contact = points[ref] if eid in endpoint_proofs else contact
            # Model endpoints allow only the existing four-pixel contact transition.
            # A real green wire beyond that transition must remain in the same net.
            outward = [contact[i]-body[i] for i in range(2)]
            length = math.dist(body, contact)
            reaches_outward = lambda edge: any(sum((p[i]-contact[i])*outward[i] for i in range(2))/length >= 5 for p in edge)
            retained = any(onid == nid and oeid != eid and project(points[ref], edge)[0] <= 3 and reaches_outward(edge) for onid, oeid, edge in edges)
            contact_proof, shared_ref = None, None
            if not retained and terminal_contacts:
                remaining = [(onid, oeid, edge) for onid, oeid, edge in edges
                             if (onid, oeid) != (nid, eid) and parse_hypergraph(output['nets'][onid]['hyperGraph'], components)]
                wire_owner = direct_green_wire_owner(points[ref], remaining, green, green_labels)
                if (wire_owner is not None and wire_owner['net'] == nid
                        and raw_colour_connected(ink, np.zeros_like(ink), [contact, points[ref]])):
                    retained = True
                    contact_proof = dict(kind='direct_green_outlet', evidence=wire_owner)
                else:
                    shared = []
                    for other, point in points.items():
                        if (other == ref or len(owners[other]) != 1 or owners[other][0] != nid
                                or math.dist(point, points[ref]) > 2 or math.dist(point, contact) > 4):
                            continue
                        if (_owned_ic_boundary(output, nid, point, ink, origin, masks) == other
                                and raw_colour_connected(ink, np.zeros_like(ink), [contact, point])):
                            shared.append(other)
                    if len(shared) == 1:
                        shared_ref = shared[0]
                        retained = True
                        contact_proof = dict(kind='complete_same_net_ic_lead', pin=shared_ref)
                    elif shared_passive_terminals:
                        from .shared_passive_contact_evidence import observe_shared_resistor_terminal
                        passive_proof = observe_shared_resistor_terminal(
                            output,rgb,origin,ref,model,junctions=junctions)
                        matches=[(a,b) for a,b in (line,line[::-1])
                                 if math.dist(a,body)<=3 and math.dist(b,points[ref])<=1]
                        if passive_proof['accepted'] and len(matches)==1:
                            shared_ref=passive_proof['resistor_pin'];retained=True
                            guard_contact=points[ref]
                            contact_proof=dict(kind='measured_shared_resistor_terminal',evidence=passive_proof)
            if not retained:
                rejected['no_remaining_outward_wire'] += 1
                continue
            protected = any(other not in {ref, shared_ref} and project(p, line)[0] <= 2 for other, p in points.items())
            protected |= any(project(p, line)[0] <= 2 and (state is not True or math.dist(p, guard_contact) > 4) for p, state in nodes)
            for onid, oeid, edge in edges:
                if (onid, oeid) == (nid, eid):
                    continue
                hits = segment_hits(line, edge)
                near_ends = [p for p in edge if project(p, line)[0] <= 2]
                if ((eid in endpoint_proofs and onid != nid and (hits or near_ends)) or
                        any(math.dist(p, guard_contact) > 4 for p in [*hits, *near_ends])):
                    protected = True
                    break
            if protected:
                rejected['protected_contact_or_branch'] += 1
                continue
            plans.append(dict(component=cid, pin=ref, net=nid, edge=eid, before=line,
                              evidence=dict(body_bbox=model['body_bbox'], lead=[body, contact], contacts=model['contacts']),
                              terminal_evidence=contact_proof,
                              **({'owned_pin_endpoint_evidence':endpoint_proofs[eid]} if eid in endpoint_proofs else {})))
    if len(plans) > max_changes:
        report['rejected'] = {'budget_exceeded': len(plans)}
        return result, report
    edge_claims = Counter((p['net'], p['edge']) for p in plans)
    for plan in plans:
        if edge_claims[(plan['net'], plan['edge'])] != 1:
            rejected['competing_edge_owner'] += 1
            continue
        del result['nets'][plan['net']]['edges'][plan['edge']]
        report['changes'].append(plan)
    report['rejected'] = dict(rejected)
    return result, report
