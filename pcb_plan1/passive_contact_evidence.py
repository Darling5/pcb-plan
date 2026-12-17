"""Experimental read-only two-terminal capacitor contact evidence; no graph edits."""
import math
import copy

import numpy as np


def _contact(red, green, point, direction):
    x, y = point
    rows = []
    for yy in range(round(y)-3, round(y)+4):
        if not 4 <= yy < red.shape[0]-4:
            continue
        for xx in range(round(x)-22, round(x)+23):
            inward = xx-direction*np.arange(1, 9)
            outward = xx+direction*np.arange(8)
            if min(*inward, *outward) < 0 or max(*inward, *outward) >= red.shape[1]:
                continue
            if (red[yy, inward].all() and green[yy, outward].all() and
                    red[yy-4:yy+5, xx-4*direction].sum() <= 5):
                rows.append((xx, yy))
    if not rows:
        return None
    # More than one distinct contact or a thick/ambiguous transverse band abstains.
    xs, ys = np.asarray(rows).T
    if np.ptp(xs) > 2 or np.ptp(ys) > 4:
        return None
    result = [float(np.median(xs)), float(np.median(ys))]
    return result if math.dist(result, point) <= 22 else None


def capacitor_contact_proposals(output, rgb, y_origin):
    pixels = np.asarray(rgb).astype(np.int16)
    red = ((pixels[:, :, 0] > pixels[:, :, 1]+25) &
           (pixels[:, :, 0] > pixels[:, :, 2]+20) & (pixels[:, :, 0] > 60))
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+20) & (pixels[:, :, 1] > 60))
    changes = []
    for cid, component in output['components'].items():
        group = output['pins'].get(cid, {})
        if component['type'] != 'c' or len(group) != 2:
            continue
        keys = list(group)
        points = [[group[k]['point']['x'], y_origin-group[k]['point']['y']] for k in keys]
        if not all(math.isfinite(v) for p in points for v in p):
            continue
        delta = np.abs(np.subtract(*points))
        axis = int(delta[1] > delta[0])
        if delta[axis] < 16 or delta[1-axis] > 3:
            continue
        contacts = []
        for i, point in enumerate(points):
            direction = 1 if point[axis] > points[1-i][axis] else -1
            p = point[::-1] if axis else point
            contact = _contact(red.T if axis else red, green.T if axis else green, p, direction)
            contacts.append(contact[::-1] if axis and contact else contact)
        if any(p is None for p in contacts):
            continue
        if (contacts[0][axis]-contacts[1][axis])*(points[0][axis]-points[1][axis]) <= 0:
            continue
        if any(math.dist(p, [pin['point']['x'], y_origin-pin['point']['y']]) <= 4
               for p in contacts for other, pins in output['pins'].items() if other != cid
               for pin in pins.values()):
            continue
        for key, before, after in zip(keys, points, contacts):
            if math.dist(before, after) > 1:
                changes.append(dict(component=cid, pin=key, before=group[key]['point'].copy(),
                                    after=dict(x=after[0], y=y_origin-after[1])))
    return changes


def refine_capacitor_contacts(output, rgb, y_origin):
    """Apply measured pairs only when existing wire contact is not broken."""
    from .edarace_bridge import parse_hypergraph
    from .topology import project

    changes = capacitor_contact_proposals(output, rgb, y_origin)
    owners = {}
    for net in output['nets'].values():
        edges = [[[p['x'], p['y']] for p in edge] for edge in net['edges'].values()]
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners.setdefault(ref, []).extend(edges)
    rejected = set()
    for row in changes:
        ref = row['component']+'.'+row['pin'].removeprefix('pin_')
        edges = owners.get(ref, [])
        distances = [min((project([row[k]['x'], row[k]['y']], edge)[0]
                          for edge in edges), default=math.inf) for k in ('before', 'after')]
        if distances[0] <= 5 < distances[1]:
            rejected.add(row['component'])
    accepted = [row for row in changes if row['component'] not in rejected]
    result = copy.deepcopy(output) if accepted else output
    for row in accepted:
        result['pins'][row['component']][row['pin']]['point'] = row['after'].copy()
    result, reanchored = reanchor_detached_capacitor_pins(result, rgb, y_origin)
    return result, dict(changes=accepted, rejected_components=sorted(rejected),
                        proposed=len(changes), reanchored=reanchored, graph_changed=False)


def reanchor_detached_capacitor_pins(output, rgb, y_origin):
    """Restore a detached pin only at a measured contact on its existing net."""
    from .capacitor_contact_geometry import capacitor_contact_models
    from .edarace_bridge import parse_hypergraph
    from .topology import project

    boxes = {cid: c['bbox'] for cid, c in output['components'].items() if 'bbox' in c}
    if not any(output['components'][cid]['type'] == 'c' for cid in boxes):
        return output, []
    models = capacitor_contact_models(rgb)
    points = {(cid, key): [pin['point']['x'], y_origin-pin['point']['y']]
              for cid, group in output['pins'].items() for key, pin in group.items()}
    nets = {}
    for nid, net in output['nets'].items():
        refs = set(parse_hypergraph(net['hyperGraph'], output['components']))
        edges = [[[p['x'], y_origin-p['y']] for p in edge] for edge in net['edges'].values()]
        nets[nid] = refs, edges

    changes = []
    for model in models:
        x, y = model['centre']
        bodies = [cid for cid, (a, b, c, d) in boxes.items()
                  if a <= x <= c and b <= y_origin-y <= d]
        if len(bodies) != 1:
            continue
        cid = bodies[0]
        group = output['pins'].get(cid, {})
        if output['components'][cid]['type'] != 'c' or set(group) != {'pin_1', 'pin_2'}:
            continue
        axis = int(model['orientation'] == 'v')
        ordered = sorted(group, key=lambda key: points[cid, key][axis])
        if not points[cid, ordered[0]][axis] < model['centre'][axis] < points[cid, ordered[1]][axis]:
            continue
        for key, target in zip(ordered, model['contacts']):
            old = points[cid, key]
            if abs(old[1-axis] - target[1-axis]) > 3 or math.dist(old, target) <= 5:
                continue
            ref = cid + '.' + key.removeprefix('pin_')
            owners = [nid for nid, (refs, _) in nets.items() if ref in refs]
            touching = [nid for nid, (_, edges) in nets.items()
                        if any(project(target, edge)[0] <= 2 for edge in edges)]
            if len(owners) != 1 or touching != owners:
                continue
            if any(project(old, edge)[0] <= 5 for edge in nets[owners[0]][1]):
                continue
            if any(identity != (cid, key) and math.dist(other, target) <= 4
                   for identity, other in points.items()):
                continue
            changes.append(dict(component=cid, pin=key, after=dict(x=target[0], y=y_origin-target[1])))
    claims = {}
    for row in changes:
        identity = row['component'], row['pin']
        claims.setdefault(identity, []).append(row)
    accepted = [rows[0] for rows in claims.values() if len(rows) == 1]
    result = copy.deepcopy(output) if accepted else output
    for row in accepted:
        result['pins'][row['component']][row['pin']]['point'] = row['after']
    return result, accepted
