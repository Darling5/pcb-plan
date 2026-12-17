"""Locally prove same-net green spans without trusting whole-region ownership."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask
from .green_wire_supplement import supplement_green_wires
from .partial_pin_review import lead_slots
from .power import _red_mask
from .resistor_contact_geometry import rectangular_resistor_contacts
from .short_wire_review import collinear_coverage, colour_support, raw_colour_connected
from .topology import project, segment_hits


def measured_tip_transition(rgb, face, slot, point, red, green):
    """Prove at most three pixels of observed chromatic ink beyond a red slot."""
    distance = math.dist(slot, point)
    length = math.dist(face, slot)
    if not 0 < distance <= 3 or length < 4 or not raw_colour_connected(red, green, [face, slot]):
        return False
    dx, dy = slot[0]-face[0], slot[1]-face[1]
    if (abs(dx*(point[1]-slot[1])-dy*(point[0]-slot[0]))/length > 1 or
            dx*(point[0]-slot[0])+dy*(point[1]-slot[1]) < 0):
        return False
    for x, y in np.linspace(slot, point, math.ceil(distance)+1):
        x, y = round(x), round(y)
        if not 0 <= x < rgb.shape[1] or not 0 <= y < rgb.shape[0]:
            return False
        r, g, b = map(int, rgb[y, x])
        if max(r, g, b) >= 180 or max(r, g)-b <= 25 or max(r, g, b)-min(r, g, b) <= 25:
            return False
    return True


def supplement_local_green_spans(output, rgb, origin, *, junctions=None, texts=None, max_new=32, rectangular_resistor_anchors=False, measured_ic_tip_transitions=False):
    """Require two unique same-net anchors, including one complete body-owned pin."""
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 0 <= max_new <= 128:
        raise ValueError('Local green span budget must be an integer in [0,128]')
    if not isinstance(rectangular_resistor_anchors, bool):
        raise ValueError('Rectangular resistor anchor mode must be boolean')
    if not isinstance(measured_ic_tip_transitions, bool):
        raise ValueError('Measured IC tip transition mode must be boolean')
    result = copy.deepcopy(output)
    report = {'added': [], 'rejected': {}}
    if junctions is None or texts is None or origin != rgb.shape[0] or max_new == 0:
        return result, report
    # Reuse unchanged image/text/body masking, stroke extraction and rim guards.
    _, observation = supplement_green_wires(output, rgb, origin, junctions=junctions, texts=texts, diagnostics=True)
    candidates = [r['segment'] for r in observation['segment_rejections']
                  if r['reason'] == 'unproven_or_conflicting_region_owner']
    candidates += [r['segment'] for r in observation['added']]
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in components.items()}
    red = _red_mask(rgb)
    green, _ = green_wire_mask(rgb)
    blank = np.zeros_like(green)
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], components):
            owners[ref].append(nid)
    pins = {cid+'.'+key.removeprefix('pin_'): (cid, pin, [pin['point']['x'], origin-pin['point']['y']])
            for cid, group in output['pins'].items() for key, pin in group.items()}
    slots = {cid: lead_slots({'bbox': boxes[cid]}, red, require_complete=True)
             for cid, c in components.items() if c['type'] in {'box', 'switch'}}
    complete = {}
    for ref, (cid, pin, point) in pins.items():
        name = pin.get('pinname')
        if (cid not in slots or len(owners[ref]) != 1 or not isinstance(name, str)
                or name.upper().replace(' ', '') in {'', 'NC', 'N/C', 'DNC', 'NO_CONNECT'}):
            continue
        choices = [s for s in slots[cid] if math.dist(point, s['point']) <= 3]
        if len(choices) != 1 or sum(other == cid and math.dist(q, choices[0]['point']) <= 3
                                   for other, _, q in pins.values()) != 1:
            continue
        face = body_end(point, boxes[cid])
        if face is None:
            continue
        support = colour_support(red, green, [face, point])
        connected = raw_colour_connected(red, green, [face, point])
        transition = (not connected and measured_ic_tip_transitions and
                      measured_tip_transition(rgb, face, choices[0]['point'], point, red, green))
        if (support['red_support'] is not None and support['red_support'] >= .5
                and (connected or transition)):
            complete[ref] = dict(face=list(face), slot=choices[0])
            if transition:
                complete[ref]['measured_tip_transition'] = dict(slot=choices[0]['point'], point=point)
    nodes = [(list(j['point']) if isinstance(j['point'], (list, tuple)) else [j['point']['x'], j['point']['y']],
              j.get('connected')) for j in junctions]
    barriers = [p for p, state in nodes if state is not True]
    barriers += [c['point'] for c in observation['potential_crossings'] if c['kind'] == 'interior_x'
                 and not any(state is True and math.dist(p, c['point']) <= 2 for p, state in nodes)]
    ink = None
    if rectangular_resistor_anchors:
        pixels = rgb.astype(np.int16)
        ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
        anchor_edges = [[[p['x'], origin-p['y']] for p in edge]
                        for net in output['nets'].values() for edge in net['edges'].values()]
        models = {}
        for cid, component in components.items():
            group = output['pins'].get(cid, {})
            if component['type'] != 'r' or len(group) != 2:
                continue
            refs = [cid+'.'+key.removeprefix('pin_') for key in group]
            if (any(len(owners[ref]) != 1 for ref in refs) or owners[refs[0]] == owners[refs[1]]
                    or not any(math.dist(pins[ref][2], end) <= 3 for ref in refs for line in candidates for end in line)):
                continue
            a, b, c, d = boxes[cid]
            x, y = (a+c)/2, (b+d)/2
            radius = 2*max(c-a, d-b)
            model = rectangular_resistor_contacts(rgb, [x, y], [x-radius, y-radius, x+radius, y+radius])
            if model is not None:
                models[cid] = model
        claims = Counter(tuple(m['body_bbox']) for m in models.values())
        for cid, model in models.items():
            if (claims[tuple(model['body_bbox'])] != 1
                    or max(abs(a-b) for a, b in zip(boxes[cid], model['body_bbox'])) > 3):
                continue
            a, b, c, d = model['body_bbox']
            if any(other != cid and min(c, box[2]) > max(a, box[0]) and min(d, box[3]) > max(b, box[1])
                   for other, box in boxes.items()):
                continue
            refs = [cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]]
            matches = [[i for i, contact in enumerate(model['contacts']) if math.dist(pins[ref][2], contact['point']) <= 3]
                       for ref in refs]
            if any(len(v) != 1 for v in matches) or matches[0] == matches[1]:
                continue
            axis = 0 if model['orientation'] == 'h' else 1
            proposed = {}
            for ref, match in zip(refs, matches):
                name = pins[ref][1].get('pinname')
                if not isinstance(name, str) or name.upper().replace(' ', '') in {'', 'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
                    break
                index = match[0]
                contact = model['contacts'][index]
                face = list(contact['point'])
                face[axis] = model['body_bbox'][axis if index == 0 else axis+2]-(1 if index else 0)
                lead = [face, contact['point']]
                if (not raw_colour_connected(red, blank, lead)
                        or not raw_colour_connected(ink, blank, [face, contact['green_contact']])
                        or any(project(p, lead)[0] <= 2 for p, _ in nodes)
                        or any(other != ref and project(p, lead)[0] <= 2 for other, (_, _, p) in pins.items())):
                    break
                contacts = [p for edge in anchor_edges for p in
                            [*segment_hits(lead, edge), *(q for q in edge if project(q, lead)[0] <= 2)]]
                if any(math.dist(p, contact['point']) > 3 for p in contacts):
                    break
                lo = [min(p[i] for p in lead)-2 for i in range(2)]
                hi = [max(p[i] for p in lead)+2 for i in range(2)]
                if any(other != cid and min(box[2], hi[0]) >= max(box[0], lo[0])
                       and min(box[3], hi[1]) >= max(box[1], lo[1]) for other, box in boxes.items()):
                    break
                proposed[ref] = dict(face=face, slot=contact, kind='rectangular_resistor', body_bbox=model['body_bbox'])
            if len(proposed) == 2:
                complete.update(proposed)
    rejected = Counter()

    def pin_reaches_end(ref, end):
        proof = complete[ref]
        if proof.get('kind') == 'rectangular_resistor':
            return raw_colour_connected(ink, blank, [proof['face'], end])
        if raw_colour_connected(red, green, [proof['face'], end]):
            return True
        transition = proof.get('measured_tip_transition')
        return bool(transition and math.dist(transition['point'], end) <= 2 and
                    raw_colour_connected(green, blank, [transition['point'], end]))

    def inspect(line, edges):
        if collinear_coverage(line, [edge for _, _, edge in edges]) > 0:
            return None, 'overlaps_existing_geometry'
        if not raw_colour_connected(green, blank, line):
            return None, 'not_continuous_raw_green'
        if any(project(p, line)[0] <= 3 for p in barriers):
            return None, 'local_disconnection_or_unresolved_x'
        lo = [min(p[i] for p in line)-1 for i in range(2)]
        hi = [max(p[i] for p in line)+1 for i in range(2)]
        if any(min(b[2], hi[0]) >= max(b[0], lo[0]) and min(b[3], hi[1]) >= max(b[1], lo[1]) for b in boxes.values()):
            return None, 'component_body_on_span'
        if any(project(p, line)[0] <= 2 and min(math.dist(p, end) for end in line) > 3 for _, _, p in pins.values()):
            return None, 'pin_in_span_interior'
        for _, _, edge in edges:
            contacts = [*segment_hits(line, edge), *(p for p in edge if project(p, line)[0] <= 2)]
            if any(min(math.dist(p, end) for end in line) > 3 for p in contacts):
                return None, 'existing_edge_in_span_interior'
        anchors = []
        for end in line:
            nearby_pins = [ref for ref, (_, _, p) in pins.items() if math.dist(p, end) <= 3]
            if any(ref not in complete for ref in nearby_pins) or len(nearby_pins) > 1:
                return None, 'unproven_or_competing_endpoint_pin'
            nets = {owners[ref][0] for ref in nearby_pins}
            proof = [dict(kind='complete_pin', pin=ref, evidence=complete[ref]) for ref in nearby_pins
                     if pin_reaches_end(ref, end)]
            for nid, eid, edge in edges:
                distance, _, nearest = project(end, edge)
                if distance > 2:
                    continue
                nets.add(nid)
                for other in edge:
                    length = math.dist(nearest, other)
                    if length < 6:
                        continue
                    probe = [nearest[i]+6*(other[i]-nearest[i])/length for i in range(2)]
                    support = colour_support(blank, green, [nearest, probe])
                    if (support['green_support'] is not None and support['green_support'] >= .8
                            and raw_colour_connected(green, blank, [end, probe])
                            and not any(project(p, [end, probe])[0] <= 2 for p in barriers)):
                        proof.append(dict(kind='existing_green_wire', net=nid, edge=eid, projection=list(nearest), probe=probe))
                        break
            if len(nets) != 1 or not proof:
                return None, 'no_unique_local_endpoint_owner'
            anchors.append(dict(net=next(iter(nets)), point=end, proofs=proof))
        if anchors[0]['net'] != anchors[1]['net']:
            return None, 'different_endpoint_nets'
        if not any(p['kind'] == 'complete_pin' for anchor in anchors for p in anchor['proofs']):
            return None, 'no_complete_pin_anchor'
        return dict(net=anchors[0]['net'], segment=line, anchors=anchors), None

    # Bounded closure makes repeated calls stable if one new span anchors another.
    for _ in range(max_new+1):
        edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
                 for nid, net in result['nets'].items() for eid, edge in net['edges'].items()]
        plans = []
        for line in candidates:
            plan, reason = inspect(line, edges)
            if plan is not None:
                plans.append(plan)
            else:
                rejected[reason] += 1
        if not plans:
            break
        if len(plans)+len(report['added']) > max_new:
            return copy.deepcopy(output), {'added': [], 'rejected': {'budget_exceeded': len(plans)+len(report['added'])}}
        for plan in plans:
            net = result['nets'][plan['net']]
            index = 1
            while 'edge_'+str(index) in net['edges']:
                index += 1
            eid = 'edge_'+str(index)
            net['edges'][eid] = [{'x': float(x), 'y': float(origin-y)} for x, y in plan['segment']]
            report['added'].append({**plan, 'edge': eid})
    report['rejected'] = dict(rejected)
    return result, report
