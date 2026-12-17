"""Fit existing voltage identities to measured node-attached T bodies."""
import copy
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph
from .node_attached_power import inspect
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project


def refine_existing_power_geometry(output, rgb, origin, *, texts=(), junctions=()):
    result = copy.deepcopy(output)
    report = {'changes': [], 'rejected': []}
    if origin != rgb.shape[0]:
        return result, report
    inventory = inspect(rgb, junctions, output)
    if len(inventory['new_body_candidates']) > 16:
        report['rejected'].append({'reason': 'body_budget'})
        return result, report
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    boxes = {cid: [c['bbox'][0], origin-c['bbox'][3], c['bbox'][2], origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    members = {nid: parse_hypergraph(net['hyperGraph'], output['components']) for nid, net in output['nets'].items()}
    lines = {nid: [[[p['x'], origin-p['y']] for p in edge] for edge in net['edges'].values()]
             for nid, net in output['nets'].items()}
    plans = []
    for cid, component in output['components'].items():
        if component['type'] != 'v' or not isinstance(component.get('value'), str):
            continue
        group = output['pins'].get(cid, {})
        if set(group) != {'pin_1'}:
            continue
        owners = [nid for nid, refs in members.items() if cid+'.1' in refs]
        if len(owners) != 1:
            continue
        old_box = boxes[cid]
        centre = [(old_box[i]+old_box[i+2])/2 for i in (0, 1)]
        labels = [t for t in texts if t.get('text') == component['value']
                  and isinstance(t.get('score'), (int, float)) and not isinstance(t['score'], bool)
                  and math.isfinite(t['score']) and .9 <= t['score'] <= 1
                  and t['bbox'][0]-2 <= centre[0] <= t['bbox'][2]+2
                  and t['bbox'][1]-2 <= centre[1] <= t['bbox'][3]+2]
        if len(labels) != 1:
            continue
        old_point = [group['pin_1']['point']['x'], origin-group['pin_1']['point']['y']]
        choices = []
        for body in inventory['new_body_candidates']:
            a, b, c, d = body['bbox']
            if any(owner != cid and min(c, box[2]) > max(a, box[0])
                   and min(d, box[3]) > max(b, box[1]) for owner, box in boxes.items()):
                continue
            # Reconstruct only the already measured circular-core separation.
            mask = red[b:d, a:c].copy()
            yy, xx = np.mgrid[b:d, a:c]
            for node in inventory['verified_nodes']:
                x, y = node['point']
                radius = math.ceil(node['core_radius'])+1
                mask[(xx-x)**2+(yy-y)**2 <= radius**2] = False
            if int(mask.sum()) != body['red_pixels']:
                continue
            view = np.rot90(mask, body['rotation'])
            axis = np.flatnonzero(view[-1])
            if not len(axis):
                continue
            u, v = float(axis.mean()), view.shape[0]-1
            width, height = c-a, d-b
            def point_at(u, v):
                x, y = ((u, v) if body['rotation'] == 0 else (width-1-v, u)
                        if body['rotation'] == 1 else (width-1-u, height-1-v)
                        if body['rotation'] == 2 else (v, height-1-u))
                return [a+x, b+y]
            tip, bar = point_at(u, v), point_at(u, 0)
            dx, dy = ((0, 1), (-1, 0), (0, -1), (1, 0))[body['rotation']]
            span = max(width, height)
            text_box = labels[0]['bbox']
            corners = [(x, y) for x in (text_box[0], text_box[2]) for y in (text_box[1], text_box[3])]
            along = [sum((p[i]-bar[i])*q for i, q in enumerate((dx, dy))) for p in corners]
            text_centre = [(text_box[i]+text_box[i+2])/2 for i in (0, 1)]
            across = abs((text_centre[0]-bar[0])*dy-(text_centre[1]-bar[1])*dx)
            if max(along) > 1 or min(along) < -4*span or across > span:
                continue
            nodes = [node for node in inventory['verified_nodes']
                     if abs((node['point'][0]-tip[0])*dy-(node['point'][1]-tip[1])*dx) <= 2
                     and 0 < (node['point'][0]-tip[0])*dx+(node['point'][1]-tip[1])*dy
                     <= math.ceil(node['core_radius'])+2]
            if len(nodes) != 1:
                continue
            node = nodes[0]
            point = node['point']
            if (project(old_point, [bar, point])[0] > 2
                    or not raw_colour_connected(red, np.zeros_like(red), [bar, point])
                    or any(j.get('connected') is False and project(j['point'], [bar, point])[0] <= 2 for j in junctions)):
                continue
            targets = [nid for nid, edges in lines.items() if any(project(point, edge)[0] <= 2 for edge in edges)]
            if targets != owners:
                continue
            outlet = False
            for line in lines[owners[0]]:
                distance, t, _ = project(point, line)
                length = math.dist(*line)
                if distance > 2 or length < 6:
                    continue
                for sign in (-1, 1):
                    fraction = t+sign*(math.ceil(node['core_radius'])+3)/length
                    if not 0 <= fraction <= 1:
                        continue
                    q = [line[0][i]+fraction*(line[1][i]-line[0][i]) for i in (0, 1)]
                    x, y = map(round, q)
                    if (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and green[y, x]
                            and raw_colour_connected(red, green, [point, q])):
                        outlet = True
            if outlet:
                choices.append({'component': cid, 'body': body, 'point': point,
                                'node': node, 'text': labels[0], 'net': owners[0]})
        if len(choices) == 1:
            plans.extend(choices)
    counts = Counter(tuple(plan['body']['bbox']) for plan in plans)
    if len(plans) > 4:
        report['rejected'].append({'reason': 'change_budget'})
        return result, report
    for plan in plans:
        if counts[tuple(plan['body']['bbox'])] != 1:
            continue
        cid = plan['component']
        a, b, c, d = plan['body']['bbox']
        x, y = plan['point']
        result['components'][cid]['bbox'] = [a, origin-d, c, origin-b]
        result['pins'][cid]['pin_1']['point'] = {'x': x, 'y': origin-y}
        report['changes'].append(plan)
    return result, report
