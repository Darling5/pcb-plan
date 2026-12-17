"""Opt-in image-proven T-junction splitting; no cross-net merging or pin edits."""
import copy
import math
import numpy as np
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .topology import project

def _pixel_arms(rgb, disk, *, include_chromatic=False):
    """Measure straight continuous arms beyond the disk, without editing edges."""
    pixels = np.asarray(rgb).astype(np.int16)
    red = _red_mask(rgb)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25))
    ink = red | green
    if include_chromatic:
        strongest = np.maximum(pixels[:, :, 0], pixels[:, :, 1])
        ink = ink | ((strongest < 250) & (strongest > pixels[:, :, 2]+12))
    x, y = disk['centre']
    left, top, right, bottom = disk['bbox']
    radius = max(right-left, bottom-top)/2
    start = math.ceil(radius)+2
    arms = {}
    for name, (dx, dy) in {'left': (-1, 0), 'right': (1, 0),
                           'up': (0, -1), 'down': (0, 1)}.items():
        ink_hits, green_hits = [], []
        for distance in range(start, start+15):
            xx, yy = round(x+dx*distance), round(y+dy*distance)
            if not (1 <= xx < red.shape[1]-1 and 1 <= yy < red.shape[0]-1):
                ink_hits.append(False)
                green_hits.append(False)
                continue
            region = (slice(yy-1, yy+2), slice(xx-1, xx+2))
            ink_hits.append(bool(ink[region].any()))
            green_hits.append(bool(green[region].any()))
        ink_fraction = sum(ink_hits)/len(ink_hits)
        green_fraction = sum(green_hits)/len(green_hits)
        arms[name] = {'continuous_ink_fraction': ink_fraction,
                      'green_fraction': green_fraction,
                      'supported': ink_fraction >= .95 and green_fraction >= .8}
    return arms

def _candidates(prediction, rgb, origin, *, include_chromatic=False):
    _, disks = raw_junction_disks(_red_mask(rgb))
    rows = []
    for net_id, net in prediction['nets'].items():
        for edge_id, edge in net.get('edges', {}).items():
            a, b = [(p['x'], p['y']) for p in edge]
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            if length < 20:
                continue
            for disk in disks.values():
                x, image_y = disk['centre']
                p = (x, origin-image_y)
                t = ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(length*length)
                if not 0 < t < 1 or min(t, 1-t)*length < 10:
                    continue
                projection = (a[0]+t*dx, a[1]+t*dy)
                error = math.dist(p, projection)
                if error > 5:
                    continue
                nearby = []
                for other_id, other in net.get('edges', {}).items():
                    if other_id == edge_id:
                        continue
                    distance = min(math.dist(p, (q['x'], q['y'])) for q in other)
                    if distance <= 12:
                        nearby.append({'edge': other_id, 'endpoint_distance': distance})
                arms = _pixel_arms(rgb, disk, include_chromatic=include_chromatic)
                rows.append({'net': net_id, 'edge': edge_id, 'disk': disk,
                             'world_centre': list(p), 'edge_distance': error,
                             'pixel_arms': arms,
                             'three_arm_evidence': sum(a['supported'] for a in arms.values()) == 3,
                             'nearby_same_net_endpoints': nearby})
    return rows

def split_proven_junction_branches(output, rgb, origin):
    result = copy.deepcopy(output)
    if origin != len(rgb):
        return result, []
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25))
    ink = red | green
    pins = [(v['point']['x'], v['point']['y'])
            for group in output['pins'].values() for v in group.values()]
    plans = []
    for row in _candidates(output, rgb, origin):
        if not row['three_arm_evidence'] or len(row['nearby_same_net_endpoints']) != 1:
            continue
        centre = row['world_centre']
        if any(math.dist(centre, p) <= 3 for p in pins):
            continue
        if any(min(c['bbox'][0], c['bbox'][2])-1 <= centre[0] <= max(c['bbox'][0], c['bbox'][2])+1
               and min(c['bbox'][1], c['bbox'][3])-1 <= centre[1] <= max(c['bbox'][1], c['bbox'][3])+1
               for c in output['components'].values() if c.get('bbox')):
            continue
        nid, eid = row['net'], row['edge']
        edges = output['nets'][nid]['edges']
        trunk = [(p['x'], p['y']) for p in edges[eid]]
        axis = 0 if abs(trunk[0][1]-trunk[1][1]) <= 3 else 1 if abs(trunk[0][0]-trunk[1][0]) <= 3 else None
        if axis is None:
            continue
        trunk_arms = ('left', 'right') if axis == 0 else ('up', 'down')
        if not all(row['pixel_arms'][k]['supported'] for k in trunk_arms):
            continue
        bid = row['nearby_same_net_endpoints'][0]['edge']
        branch = [(p['x'], p['y']) for p in edges[bid]]
        end = min(range(2), key=lambda i: math.dist(branch[i], centre))
        point, other = branch[end], branch[1-end]
        radius = max(row['disk']['bbox'][2]-row['disk']['bbox'][0],
                     row['disk']['bbox'][3]-row['disk']['bbox'][1])/2
        if (not 1 < math.dist(point, centre) <= radius+3 or
                math.dist(other, centre) < radius+7 or
                abs(point[axis]-other[axis]) > 2 or
                abs(point[axis]-centre[axis]) > 2 or
                any(math.dist(point, p) <= 2 for p in pins)):
            continue
        direction = ('down' if other[1] < centre[1] else 'up') if axis == 0 else ('left' if other[0] < centre[0] else 'right')
        if not row['pixel_arms'][direction]['supported']:
            continue
        # A foreign net close to this disk makes the ownership claim ambiguous.
        if any(project(centre, [(p['x'], p['y']) for p in edge])[0] <= radius+3
               for owner, net in output['nets'].items() if owner != nid
               for edge in net['edges'].values()):
            continue
        samples = max(2, math.ceil(math.dist(point, centre))+1)
        supported = True
        for t in np.linspace(0, 1, samples):
            x = round(point[0]+t*(centre[0]-point[0]))
            y = round(origin-point[1]-t*(centre[1]-point[1]))
            if not (1 <= x < ink.shape[1]-1 and 1 <= y < ink.shape[0]-1 and ink[y-1:y+2, x-1:x+2].any()):
                supported = False
                break
        if supported:
            plans.append((row, bid, end))
    # Reject overlapping edits instead of allowing order-dependent outcomes.
    used = [(r['net'], e) for r, bid, _ in plans for e in (r['edge'], bid)]
    if len(used) != len(set(used)) or len(plans) > 16:
        return result, []
    report = []
    for row, bid, end in plans:
        edges = result['nets'][row['net']]['edges']
        a, b = edges[row['edge']]
        centre = dict(zip(('x', 'y'), row['world_centre']))
        edges[row['edge']] = [a, copy.deepcopy(centre)]
        edges[bid][end] = copy.deepcopy(centre)
        new_id = next('edge_'+str(i) for i in range(1, len(edges)+2) if 'edge_'+str(i) not in edges)
        edges[new_id] = [copy.deepcopy(centre), b]
        report.append(row)
    assert result['components'] == output['components'] and result['pins'] == output['pins']
    assert set(result['nets']) == set(output['nets'])
    assert all(result['nets'][n]['hyperGraph'] == output['nets'][n]['hyperGraph'] for n in output['nets'])
    return result, report


def split_filled_green_junctions(output, image, origin):
    """Split verified green trunks without moving terminals or merging nets."""
    from collections import defaultdict
    from .green_wire_layer import green_wire_mask
    from .measured_green_junctions import observe_green_junctions
    height = len(image)
    if origin != height:
        return output, []
    green, _ = green_wire_mask(image)
    nodes = [n['point'] for n in observe_green_junctions(green.astype(bool))['nodes']
             if n['connected']]
    edges = {(nid, eid): [(p['x'], height-p['y']) for p in edge]
             for nid, net in output['nets'].items() for eid, edge in net['edges'].items()}
    plans = defaultdict(list)
    for point in nodes:
        x, y = point
        if any(a-1 <= x <= c+1 and b-1 <= height-y <= d+1
               for cpt in output['components'].values() if cpt.get('bbox')
               for a, b, c, d in [cpt['bbox']]):
            continue
        nearby = [(key, edge, projection) for key, edge in edges.items()
                  if (projection := project(point, edge))[0] <= 5]
        owners = {key[0] for key, _, _ in nearby}
        if len(owners) != 1:
            continue
        for key, edge, (dist, t, projected) in nearby:
            if dist > 2 or min(t, 1-t)*math.dist(*edge) < 6:
                continue
            a,b = edge
            dx, dy = abs(a[0]-b[0]), abs(a[1]-b[1])
            if min(dx,dy) > 2:
                continue
            axis = int(dy > dx)
            # A segment that continues into red symbol ink is not a verified
            # green trunk. Leave that lead/edge reconstruction to its owner.
            samples = np.linspace(a, b, max(2, math.ceil(math.dist(a,b)) + 1))
            if sum(green[max(0,round(v)-1):round(v)+2,max(0,round(u)-1):round(u)+2].any()
                   for u,v in samples) < .9 * len(samples):
                continue
            if any(other != key and abs(branch[0][axis]-branch[1][axis]) <= 2
                   and min(math.dist(point,p) for p in branch) <= 5
                   and math.dist(*branch) >= 7 for other,branch,_ in nearby):
                plans[key].append((t, projected))
    if not plans:
        return output, []
    result = copy.deepcopy(output)
    for (nid,eid), splits in plans.items():
        a,b = edges[nid,eid]
        points = [a, *[p for _,p in sorted(set(splits))], b]
        net = result['nets'][nid]['edges']
        for index, (u,v) in enumerate(zip(points,points[1:])):
            key = eid
            if index:
                serial = len(net)+1
                while f'edge_{serial}' in net:
                    serial += 1
                key = f'edge_{serial}'
            net[key] = [dict(x=x,y=height-y) for x,y in [u,v]]
    return result, [
        dict(net=nid, edge=eid, original=edges[nid, eid], nodes=splits)
        for (nid, eid), splits in plans.items()
    ]
