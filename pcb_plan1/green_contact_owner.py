"""Prove direct contact to one existing owner through undilated green ink."""
import math

import numpy as np

from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def _near_regions(labels, point):
    x, y = map(round, point)
    if not 1 <= x < labels.shape[1]-1 or not 1 <= y < labels.shape[0]-1:
        return set()
    return set(map(int, np.unique(labels[y-1:y+2, x-1:x+2])))-{0}


def direct_green_wire_owner(point, edges, green, labels):
    regions = _near_regions(labels, point)
    if len(regions) != 1:
        return None
    candidates = []
    for nid, eid, line in edges:
        distance, _, nearest = project(point, line)
        if distance > 2 or _near_regions(labels, nearest) != regions:
            continue
        for end in line:
            length = math.dist(nearest, end)
            if length < 6:
                continue
            outward = [nearest[i]+6*(end[i]-nearest[i])/length for i in range(2)]
            if (raw_colour_connected(green, np.zeros_like(green), [point, outward])
                    and colour_support(np.zeros_like(green), green, [nearest, outward])['green_support'] >= .8):
                candidates.append(dict(net=nid, edge=eid, projection=list(nearest), green_probe=outward))
                break
    owners = {c['net'] for c in candidates}
    return dict(net=next(iter(owners)), direct_green_contacts=candidates) if len(owners) == 1 else None
