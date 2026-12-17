"""Opt-in visible same-net missing branch recovery; never fills white gaps."""
import copy
import math
import cv2
import numpy as np
from .junction_branch_geometry import _candidates
from .power import _red_mask
from .topology import project
from .wire_refinement import REF

def chromatic_ink(rgb):
    """Include dark red/green mixtures, excluding white gaps and blue text."""
    p = rgb.astype(np.int16)
    strongest = np.maximum(p[:,:,0], p[:,:,1])
    return (strongest < 250) & (strongest > p[:,:,2]+12)

def segment_distance(a, b):
    def cross(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    overlap = all(max(min(a[0][i],a[1][i]),min(b[0][i],b[1][i])) <=
                  min(max(a[0][i],a[1][i]),max(b[0][i],b[1][i])) for i in (0,1))
    if (overlap and cross(*a,b[0])*cross(*a,b[1]) <= 0
            and cross(*b,a[0])*cross(*b,a[1]) <= 0):
        return 0.
    return min(*(project(p,b)[0] for p in a), *(project(p,a)[0] for p in b))

def route_conflicts(output, net_id, segment, terminal):
    for owner, net in output['nets'].items():
        if owner != net_id and any(segment_distance(segment, [(p['x'],p['y']) for p in edge]) <= 3
                                   for edge in net['edges'].values()):
            return True
    for c in output['components'].values():
        if not c.get('bbox'):
            continue
        x0,y0,x1,y1 = c['bbox']
        x0,x1 = min(x0,x1)-1,max(x0,x1)+1
        y0,y1 = min(y0,y1)-1,max(y0,y1)+1
        corners = [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        if (any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for p in segment) or
                any(segment_distance(segment,[corners[i],corners[(i+1)%4]]) == 0 for i in range(4))):
            return True
    for cid, pins in output['pins'].items():
        for key, pin in pins.items():
            if (cid,key) == terminal:
                continue
            if project((pin['point']['x'],pin['point']['y']),segment)[0] <= 2:
                return True
    return False

def connected_corridor(ink, a, b):
    """Require one actual pixel component, not just overlapping sample windows."""
    x0 = max(0, math.floor(min(a[0], b[0]))-3)
    y0 = max(0, math.floor(min(a[1], b[1]))-3)
    x1 = min(ink.shape[1], math.ceil(max(a[0], b[0]))+4)
    y1 = min(ink.shape[0], math.ceil(max(a[1], b[1]))+4)
    if x1 <= x0 or y1 <= y0:
        return False
    corridor = np.zeros((y1-y0, x1-x0), np.uint8)
    aa = (round(a[0]-x0), round(a[1]-y0))
    bb = (round(b[0]-x0), round(b[1]-y0))
    cv2.line(corridor, aa, bb, 1, thickness=3)
    _, labels = cv2.connectedComponents((ink[y0:y1, x0:x1] & (corridor > 0)).astype(np.uint8), 8)
    def endpoint_labels(q):
        x, y = q
        values = labels[max(0,y-1):min(labels.shape[0],y+2), max(0,x-1):min(labels.shape[1],x+2)]
        return set(np.unique(values))-{0}
    return bool(endpoint_labels(aa) & endpoint_labels(bb))

def inspect_missing(output, rgb, origin, *, include_chromatic_arms=False):
    pixels = rgb.astype(np.int16)
    dominant = _red_mask(rgb) | ((pixels[:,:,1] > pixels[:,:,0]+25) & (pixels[:,:,1] > pixels[:,:,2]+25))
    ink = dominant | chromatic_ink(rgb)
    rows = []
    for candidate in _candidates(output, rgb, origin, include_chromatic=include_chromatic_arms):
        if not candidate['three_arm_evidence'] or candidate['nearby_same_net_endpoints']:
            continue
        net = output['nets'][candidate['net']]
        trunk = [(p['x'], p['y']) for p in net['edges'][candidate['edge']]]
        horizontal = abs(trunk[0][1]-trunk[1][1]) <= 3
        vertical = abs(trunk[0][0]-trunk[1][0]) <= 3
        if horizontal == vertical:
            continue
        trunk_arms = ('left','right') if horizontal else ('up','down')
        if not all(candidate['pixel_arms'][k]['supported'] for k in trunk_arms):
            continue
        centre = candidate['world_centre']
        terminals = []
        for cid, number in REF.findall(net['hyperGraph']):
            pin = output['pins'].get(cid, {}).get('pin_'+number)
            if not pin:
                continue
            p = [pin['point']['x'], pin['point']['y']]
            dx, dy = p[0]-centre[0], p[1]-centre[1]
            distance = math.hypot(dx,dy)
            if not 10 <= distance <= 80 or (abs(dx) if horizontal else abs(dy)) > 2:
                continue
            direction = ('up' if dy > 0 else 'down') if horizontal else ('right' if dx > 0 else 'left')
            if not candidate['pixel_arms'][direction]['supported']:
                continue
            if not connected_corridor(ink, (centre[0],origin-centre[1]), (p[0],origin-p[1])):
                continue
            if route_conflicts(output, candidate['net'], [centre,p], (cid,'pin_'+number)):
                continue
            terminals.append({'component':cid,'pin':number,'point':p,'distance':distance,
                              'continuous_pixel_component':True,
                              'dominant_red_green_alone_connected':connected_corridor(dominant, (centre[0],origin-centre[1]), (p[0],origin-p[1])),
                              'already_in_same_hypergraph':True})
        rows.append({'junction':candidate,'terminals':terminals,
                     'unique_terminal_evidence':len(terminals)==1})
    return rows

def recover_missing_junction_branches(output, rgb, origin, *, include_chromatic_arms=False):
    result = copy.deepcopy(output)
    if not isinstance(include_chromatic_arms, bool):
        raise ValueError('Chromatic junction arm mode must be boolean')
    if origin != len(rgb):
        return result, []
    plans = [r for r in inspect_missing(output, rgb, origin, include_chromatic_arms=include_chromatic_arms)
             if r['unique_terminal_evidence']]
    used = [(r['junction']['net'],r['junction']['edge']) for r in plans]
    if len(plans) > 16 or len(set(used)) != len(used):
        return result, []
    for row in plans:
        candidate = row['junction']
        edges = result['nets'][candidate['net']]['edges']
        a,b = edges[candidate['edge']]
        centre = dict(zip(('x','y'),candidate['world_centre']))
        pin = dict(zip(('x','y'),row['terminals'][0]['point']))
        edges[candidate['edge']] = [a,copy.deepcopy(centre)]
        for edge in ([copy.deepcopy(centre),b],[copy.deepcopy(centre),pin]):
            key = next('edge_'+str(i) for i in range(1,len(edges)+2) if 'edge_'+str(i) not in edges)
            edges[key] = edge
    assert result['components'] == output['components'] and result['pins'] == output['pins']
    assert set(result['nets']) == set(output['nets'])
    assert all(result['nets'][n]['hyperGraph'] == output['nets'][n]['hyperGraph'] for n in output['nets'])
    return result, plans
