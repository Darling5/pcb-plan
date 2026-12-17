"""Refine existing isolated T-power contacts without changing identity or nets."""
import copy
from collections import Counter
import math
import numpy as np

from .edarace_bridge import parse_hypergraph
from .power import _red_mask, _voltage_projection_plan, fit_voltage_symbol_body, voltage_body_candidates, voltage_body_contact
from .topology import project


def refine_isolated_power_contacts(output, rgb, origin, *, junctions=None,
                                   allow_bar_join_flare=False, allow_arrow_bodies=False,
                                   max_changes=8,measured_green_contacts=False):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if not isinstance(allow_bar_join_flare, bool):
        raise ValueError('Power bar join flare mode must be boolean')
    if not isinstance(allow_arrow_bodies, bool):
        raise ValueError('Power arrow body mode must be boolean')
    if type(measured_green_contacts) is not bool:
        raise ValueError('Measured green voltage contacts require boolean mode')
    if not isinstance(max_changes, int) or isinstance(max_changes, bool) or not 0 <= max_changes <= 32:
        raise ValueError('Isolated power contact budget must be an integer in [0,32]')
    if origin != len(rgb) or junctions is None or not max_changes:
        return result, report
    bodies = voltage_body_candidates(rgb)
    if allow_bar_join_flare:
        known = {tuple(body['bbox']) for body in bodies}
        bodies += [body for body in voltage_body_candidates(rgb, allow_bar_join_flare=True)
                   if tuple(body['bbox']) not in known]
    if allow_arrow_bodies:
        from .power_arrow_evidence import arrow_body_candidates
        bodies += arrow_body_candidates(rgb)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    points = {(cid, key): [pin['point']['x'], origin-pin['point']['y']]
              for cid, group in output['pins'].items() for key, pin in group.items()}
    members = {nid: set(parse_hypergraph(net['hyperGraph'], output['components']))
               for nid, net in output['nets'].items()}
    locations, segments = [], []
    for nid, net in output['nets'].items():
        for eid, edge in net['edges'].items():
            locations.append((nid, eid))
            segments.append([[point['x'], origin-point['y']] for point in edge])
    red = _red_mask(rgb)
    plans = []
    for cid, component in output['components'].items():
        if component['type'] != 'v' or set(output['pins'].get(cid, {})) != {'pin_1'}:
            continue
        if measured_green_contacts and str(output['pins'][cid]['pin_1'].get('pinname','')).upper().replace(' ','') in {'NC','N/C','DNC','NO_CONNECT'}:
            continue
        owners = [nid for nid, refs in members.items() if cid+'.1' in refs]
        if len(owners) != 1:
            continue
        old = points[cid, 'pin_1']
        body = fit_voltage_symbol_body(rgb, [old[0]-1, old[1]-1, old[0]+1, old[1]+1],
            blocked_boxes=[box for owner, box in boxes.items() if owner != cid], candidates=bodies)
        if body is None:
            continue
        contact = voltage_body_contact(rgb, body, segments)
        if contact is None and measured_green_contacts:
            contact=voltage_body_contact(rgb,body,segments,measured_green_contact=True)
        if contact is None:
            continue
        others = [point for identity, point in points.items() if identity != (cid, 'pin_1')]
        lead_ink=red
        if measured_green_contacts and 'red_stem_endpoint' in contact:
            # Only the measured red-tail -> first green interface can contain
            # mixed colour. Never extend permission beyond the first green row.
            start=contact['red_stem_endpoint'];stop=contact['point'];dx,dy=contact['direction']
            axis=0 if dx else 1;cross=1-axis
            bounds=[None,None]
            bounds[axis]=slice(math.floor(min(start[axis],stop[axis])),math.ceil(max(start[axis],stop[axis]))+1)
            bounds[cross]=slice(max(0,math.ceil(start[cross]-1.5)),math.floor(start[cross]+1.5)+1)
            region=(bounds[1],bounds[0]);pixels=rgb[region].astype(np.int16)
            chromatic=(np.maximum(pixels[:,:,0],pixels[:,:,1])>pixels[:,:,2]+25)&(pixels.max(axis=2)-pixels.min(axis=2)>25)
            lead_ink=red.copy();lead_ink[region]|=chromatic
        updates, reason = _voltage_projection_plan(lead_ink, body, contact, segments, others)
        if reason or not updates or any(locations[u['wire']][0] != owners[0] for u in updates):
            continue
        protected = False
        for update in updates:
            interval = [update['before'], update['after']]
            if any(project(point, interval)[0] <= 2 for point in others):
                protected = True
            for node in junctions:
                point = node['point']
                if isinstance(point, dict):
                    point = [point['x'], point['y']]
                if project(point, interval)[0] <= 2:
                    protected = True
        if not protected:
            plans.append({'component': cid, 'before': old, 'point': contact['point'],
                          'body': body, 'contact': contact, 'updates': updates})
    claims = Counter((u['wire'], u['end']) for plan in plans for u in plan['updates'])
    body_claims = Counter(tuple(plan['body']['bbox']) for plan in plans)
    if len(plans) > max_changes:
        return result, report
    for plan in plans:
        if body_claims[tuple(plan['body']['bbox'])] != 1 or any(claims[u['wire'], u['end']] != 1 for u in plan['updates']):
            continue
        x, y = plan['point']
        result['pins'][plan['component']]['pin_1']['point'] = {'x': float(x), 'y': float(origin-y)}
        for update in plan['updates']:
            nid, eid = locations[update['wire']]
            x, y = update['after']
            result['nets'][nid]['edges'][eid][update['end']] = {'x': float(x), 'y': float(origin-y)}
        report['changes'].append(plan)
    return result, report
