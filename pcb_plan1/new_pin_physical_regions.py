"""Image-only proposals for isolated new-pin regions. No prediction mutation."""
import math

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .green_wire_layer import green_wire_mask
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .topology import project, segment_hits


def propose_new_regions(output, extended, added_refs, rgb, y_origin, *, max_new=16):
    """Require a complete owned lead and an uninterrupted outward raw-green edge.

    These are proposals, not permission to copy an entire provisional graph.
    Old geometry, other pins, or other bodies in the corridor force abstention.
    """
    if type(max_new) is not int or not 0 <= max_new <= 16:
        raise ValueError('Invalid isolated-region budget')
    report = dict(proposals=[], rejected=[], prediction_mutated=False)
    green, _ = green_wire_mask(rgb)
    red = _red_mask(rgb)
    image_point = lambda p: [p['x'], y_origin-p['y']]
    old_edges = [[image_point(p) for p in edge] for net in output['nets'].values()
                 for edge in net['edges'].values()]
    old_pins = [image_point(p['point']) for group in output['pins'].values() for p in group.values()]
    boxes = {cid: [c['bbox'][0], y_origin-c['bbox'][3], c['bbox'][2], y_origin-c['bbox'][1]]
             for cid, c in output['components'].items()}
    occurrences = {ref: sum(ref in parse_hypergraph(n['hyperGraph'], output['components'])
                            for n in extended['nets'].values()) for ref in added_refs}
    for nid, net in extended['nets'].items():
        members = set(parse_hypergraph(net['hyperGraph'], output['components']))
        if not members & added_refs or members-added_refs:
            continue
        reason = None
        if len(members) != 1 or len(net['edges']) != 1:
            reason = 'requires_single_pin_single_edge'
        else:
            ref = next(iter(members))
            cid, number = split_ref(ref, output['components'])
            name = extended['pins'][cid]['pin_'+number]['pinname']
            point = image_point(extended['pins'][cid]['pin_'+number]['point'])
            edge = [image_point(p) for p in next(iter(net['edges'].values()))]
            distance, parameter, start = project(point, edge)
            axis = 0 if abs(edge[0][1]-edge[1][1]) <= 1e-6 else 1
            far = max(edge, key=lambda p: math.dist(p, point))
            face = body_end(point, boxes[cid])
            slots = lead_slots(dict(bbox=boxes[cid]), red, require_complete=True)
            owned = [slot for slot in slots if math.dist(slot['point'], point) <= 2]
            line = [list(start), list(far)]
            length = math.dist(*line)
            if not name or name.upper().replace(' ', '') in {'NC', 'N/C', 'DNC', 'NO_CONNECT'}:
                reason = 'no_connect_or_unnamed'
            elif occurrences[ref] != 1:
                reason = 'multiple_regions'
            elif output['components'][cid]['type'] != 'box' or len(owned) != 1 or face is None:
                reason = 'no_unique_complete_owned_lead'
            elif abs(edge[0][1-axis]-edge[1][1-axis]) > 1e-6 or distance > 1 or not 3 <= length <= 1024:
                reason = 'unsupported_geometry'
            elif min(math.dist(point, p) for p in edge) > 24 or not 0 <= parameter <= 1:
                reason = 'pin_not_near_edge_end'
            elif sum((point[k]-face[k])*(far[k]-point[k]) for k in (0, 1)) <= 0:
                reason = 'not_outward'
            elif any(project(p, line)[0] <= 3 for p in old_pins):
                reason = 'old_pin_corridor'
            elif any(segment_hits(line, e) or min(project(p, e)[0] for p in line) <= 3
                     or min(project(p, line)[0] for p in e) <= 3 for e in old_edges):
                reason = 'old_wire_corridor'
            elif any(other != cid and all(min(max(line[0][k], line[1][k]), box[k+2]+2)
                     >= max(min(line[0][k], line[1][k]), box[k]-2) for k in (0, 1))
                     for other, box in boxes.items()):
                reason = 'foreign_body_corridor'
            else:
                samples = np.linspace(*line, math.ceil(length)+1)
                supported = []
                for i, p in enumerate(samples):
                    x, y = map(round, p)
                    if not 1 <= x < green.shape[1]-1 or not 1 <= y < green.shape[0]-1:
                        supported.append(False)
                        continue
                    ys, xs = (slice(y-1, y+2), x) if axis == 0 else (y, slice(x-1, x+2))
                    supported.append(bool(green[ys, xs].any() or i < 2 and red[ys, xs].any()))
                contact_red = np.zeros_like(red)
                sx, sy = map(round, start)
                contact_red[max(0, sy-1):sy+2, max(0, sx-1):sx+2] = red[max(0, sy-1):sy+2, max(0, sx-1):sx+2]
                if not all(supported) or not raw_colour_connected(contact_red, green, line):
                    reason = 'raw_pixel_gap_or_non_green_end'
                else:
                    report['proposals'].append(dict(ref=ref, extended_net=nid,
                        edge=[dict(x=p[0], y=y_origin-p[1]) for p in line],
                        removed_inside_stub=math.dist(start, min(edge, key=lambda p: math.dist(p, point))),
                        raw_supported_samples=len(supported)))
        if reason:
            report['rejected'].append(dict(extended_net=nid, refs=sorted(members), reason=reason))
    if len(report['proposals']) > max_new:
        report['rejected'].append(dict(reason='whole_image_budget_exceeded'))
        report['proposals'] = []
    return report
