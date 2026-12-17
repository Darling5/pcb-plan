"""Separate uniquely owned measured resistor leads from emitted wire spans."""
import copy
import math
from collections import Counter, defaultdict

from .edarace_bridge import parse_hypergraph
from .resistor_contact_geometry import rectangular_resistor_contacts
from .topology import project, segment_hits


def trim_owned_resistor_leads(output, rgb, origin, *, junctions=None, max_changes=32):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': {}}
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 128:
        raise ValueError('Resistor emission budget must be an integer in [0,128]')
    if junctions is None or origin != rgb.shape[0] or not max_changes:
        return result, report
    components = output['components']
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in components.items()}
    pins = {cid+'.'+key.removeprefix('pin_'): [p['point']['x'], origin-p['point']['y']]
            for cid, group in output['pins'].items() for key, p in group.items()}
    owners = defaultdict(list)
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], components):
            owners[ref].append(nid)
    edges = [(nid, eid, [[p['x'], origin-p['y']] for p in edge])
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()]
    models = {}
    for cid, c in components.items():
        if c['type'] != 'r' or len(output['pins'].get(cid, {})) != 2:
            continue
        a, b, d, e = boxes[cid]
        x, y = (a+d)/2, (b+e)/2
        radius = 2*max(d-a, e-b)
        model = rectangular_resistor_contacts(rgb, [x, y], [x-radius, y-radius, x+radius, y+radius],
                                              allow_dark_red=True)
        if model is not None:
            models[cid] = model
    claims = Counter(tuple(m['body_bbox']) for m in models.values())
    rejected, plans = Counter(), []
    for cid, model in models.items():
        box = model['body_bbox']
        if claims[tuple(box)] != 1 or max(abs(a-b) for a, b in zip(box, boxes[cid])) > 3:
            rejected['ambiguous_body'] += 1
            continue
        if any(other != cid and min(box[2], b[2]) > max(box[0], b[0]) and
               min(box[3], b[3]) > max(box[1], b[1]) for other, b in boxes.items()):
            rejected['other_body_owner'] += 1
            continue
        axis = 0 if model['orientation'] == 'h' else 1
        refs = sorted((cid+'.'+key.removeprefix('pin_') for key in output['pins'][cid]),
                      key=lambda ref: pins[ref][axis])
        if any(len(owners[ref]) != 1 for ref in refs) or owners[refs[0]] == owners[refs[1]]:
            rejected['ambiguous_pin_nets'] += 1
            continue
        valid = True
        for index, ref in enumerate(refs):
            contact = model['contacts'][index]['point']
            face = list(contact)
            face[axis] = box[axis] if index == 0 else box[axis+2]-1
            if project(pins[ref], [face, contact])[0] > 3:
                valid = False
        if not valid:
            rejected['unproven_pin_sides'] += 1
            continue
        for index, ref in enumerate(refs):
            nid = owners[ref][0]
            contact = model['contacts'][index]['point']
            green = model['contacts'][index]['green_contact']
            # A contact already near the green boundary needs no replacement.
            if math.dist(pins[ref], green) <= 4:
                continue
            options = [(eid, line, end) for onid, eid, line in edges if onid == nid
                       for end in range(2) if math.dist(line[end], pins[ref]) <= 3]
            if len(options) != 1:
                rejected['ambiguous_owned_edge'] += 1
                continue
            eid, line, end = options[0]
            direction = -1 if index == 0 else 1
            if (abs(line[0][1-axis]-line[1][1-axis]) > 1 or project(green, line)[0] > 2 or
                    direction*(line[1-end][axis]-green[axis]) < 5):
                rejected['no_outward_wire'] += 1
                continue
            removed = [line[end], green]
            protected = any(other != ref and project(point, removed)[0] <= 3
                            for other, point in pins.items())
            for node in junctions:
                point = node['point']
                if isinstance(point, dict):
                    point = [point['x'], point['y']]
                if project(point, removed)[0] <= 3:
                    protected = True
            for onid, oeid, other in edges:
                if (onid, oeid) == (nid, eid):
                    continue
                if (any(project(p, removed)[0] <= 3 for p in other) or
                        segment_hits(removed, other)):
                    protected = True
            for other, b in boxes.items():
                if other == cid:
                    continue
                corners = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
                if (any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in removed) or
                        any(segment_hits(removed, [corners[i], corners[(i+1) % 4]]) for i in range(4))):
                    protected = True
            if protected:
                rejected['protected_removed_interval'] += 1
                continue
            new_line = copy.deepcopy(line)
            new_line[end] = list(green)
            plans.append(dict(component=cid, ref=ref, net=nid, edge=eid, before=line,
                              after=new_line, pin_before=pins[ref], pin_after=contact, evidence=model))
    edge_claims = Counter((p['net'], p['edge']) for p in plans)
    plans = [p for p in plans if edge_claims[p['net'], p['edge']] == 1]
    if len(plans) > max_changes:
        rejected['change_budget'] += len(plans)
        plans = []
    for plan in plans:
        result['nets'][plan['net']]['edges'][plan['edge']] = [
            {'x': x, 'y': origin-y} for x, y in plan['after']]
        key = 'pin_'+plan['ref'][len(plan['component'])+1:]
        x, y = plan['pin_after']
        result['pins'][plan['component']][key]['point'] = {'x': x, 'y': origin-y}
    report['changes'] = plans
    report['rejected'] = dict(rejected)
    return result, report
