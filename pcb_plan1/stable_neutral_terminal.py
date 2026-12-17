"""Read-only multithreshold evidence for an observed open terminal marker."""
import math
import copy
from collections import Counter

import numpy as np

from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .terminal_marker_review import _terminal_marker_candidates, terminal_marker
from .edarace_bridge import parse_hypergraph, split_ref
from .topology import project


def observe_stable_neutral_terminal(rgb, point, box, *, peer_markers):
    """Require same-body peer markers, stable shape, red lead and raw continuity.

    Image coordinates only. This does not remove any network, pin or edge.
    peer_markers must be independently observed by the original strict detector
    on other pins of this same existing component.
    """
    reject = lambda reason: dict(accepted=False, reason=reason,
                                prediction_mutation_authorized=False)
    unique = []
    for peer in peer_markers:
        if math.dist(peer, point) > 10 and all(math.dist(peer, old) > 10 for old in unique):
            unique.append(peer)
    if len(unique) < 2:
        return reject('insufficient_independent_same_body_peers')
    observations = []
    for threshold in (180, 190, 200):
        candidates = _terminal_marker_candidates(rgb, point, box, threshold)
        if len(candidates) != 1:
            return reject('shape_not_unique_at_all_thresholds')
        observations.append(dict(threshold=threshold, **candidates[0]))
    if any(math.dist(a['point'], b['point']) > 1 for a in observations for b in observations):
        return reject('unstable_marker_centre')
    if any(max(abs(a['bbox'][i]-b['bbox'][i]) for i in range(4)) > 2
           for a in observations for b in observations):
        return reject('unstable_marker_extent')
    centre = np.median([o['point'] for o in observations], axis=0).tolist()
    a, b, c, d = box; x, y = centre
    faces = [face for condition, face in ((x<a and b<=y<=d, [a,y]),
             (x>c and b<=y<=d, [c,y]), (y<b and a<=x<=c, [x,b]),
             (y>d and a<=x<=c, [x,d])) if condition]
    if len(faces) != 1 or not 7 <= math.dist(faces[0], centre) <= 64:
        return reject('no_bounded_outward_lead')
    left = max(0, math.floor(min(faces[0][0], x))-3)
    top = max(0, math.floor(min(faces[0][1], y))-3)
    right = min(rgb.shape[1], math.ceil(max(faces[0][0], x))+4)
    bottom = min(rgb.shape[0], math.ceil(max(faces[0][1], y))+4)
    patch = rgb[top:bottom, left:right].astype(np.int16)
    red = _red_mask(patch)
    neutral = (patch.max(axis=2)<220) & (patch.max(axis=2)-patch.min(axis=2)<35)
    line = [[u-left, v-top] for u, v in (faces[0], centre)]
    if not raw_colour_connected(red, neutral, line):
        return reject('raw_inward_lead_disconnected')
    l,t,r,bottom = observations[0]['bbox']
    pixels = rgb[t:bottom, l:r].astype(np.int16)
    grey = (pixels.max(axis=2)<180) & (pixels.max(axis=2)-pixels.min(axis=2)<35)
    levels = pixels.max(axis=2)[grey]
    if not levels.size or float(np.median(levels)) < 100 or float((levels<60).mean()) > .15:
        return reject('black_glyph_instead_of_grey_marker')
    return dict(accepted=True, reason='stable_same_body_open_terminal_marker',
                point=centre, body_face=faces[0], observations=observations,
                independent_peer_count=len(unique), prediction_mutation_authorized=False)


def observe_stable_terminal_singletons(output, rgb, origin):
    """Propose reviews for uniquely owned empty singleton nets, without edits."""
    groups = {nid: parse_hypergraph(net.get('hyperGraph'), output['components'])
              for nid, net in output['nets'].items()}
    counts = Counter(ref for group in groups.values() for ref in group)
    peers_by_component = {}; proposals = []; rejected = []
    eligible = [(nid, group[0]) for nid, group in groups.items()
                if len(group) == 1 and counts[group[0]] == 1 and
                output['nets'][nid].get('edges') == {}]
    if len(eligible) > 128:
        return dict(proposals=[], rejected=[dict(reason='singleton_budget')],
                    prediction_mutation_authorized=False)
    for nid, ref in eligible:
        resolved = split_ref(ref, output['components'])
        if resolved is None: continue
        cid, number = resolved; component = output['components'][cid]
        pins = output.get('pins', {}).get(cid, {})
        pin = pins.get('pin_'+number)
        if component.get('type') != 'box' or pin is None or len(pins) > 256: continue
        a,b,c,d = component['bbox']; box = [a,origin-d,c,origin-b]
        point = [pin['point']['x'], origin-pin['point']['y']]
        if cid not in peers_by_component:
            peers_by_component[cid] = [m for p in pins.values()
                if (m := terminal_marker(rgb, [p['point']['x'], origin-p['point']['y']], box))
                is not None]
        proof = observe_stable_neutral_terminal(rgb, point, box,
                                               peer_markers=peers_by_component[cid])
        if proof['accepted']:
            lead = [proof['body_face'], proof['point']]
            for other_cid, other_pins in output.get('pins', {}).items():
                if any((other_cid, key) != (cid, 'pin_'+number) and
                       project([p['point']['x'], origin-p['point']['y']], lead)[0] <= 3
                       for key, p in other_pins.items()):
                    proof = dict(accepted=False, reason='another_terminal_on_observed_lead',
                                 prediction_mutation_authorized=False)
                    break
        row = dict(net=nid, pin=ref, proof=proof)
        (proposals if proof['accepted'] else rejected).append(row)
    return dict(proposals=proposals, rejected=rejected,
                prediction_mutation_authorized=False)


def prune_stable_terminal_singletons(output, rgb, origin, *, max_changes=4):
    """Candidate operation: only remove proven empty singleton network records.

    All components, pins, coordinates, wires and remaining memberships survive.
    This is not enabled by any pipeline configuration until explicitly wired in.
    """
    if type(max_changes) is not int or not 0 <= max_changes <= 16:
        raise ValueError('max_changes must be an integer in [0,16]')
    result = copy.deepcopy(output)
    evidence = observe_stable_terminal_singletons(output, rgb, origin)
    plans = evidence['proposals']
    if len(plans) > max_changes:
        return result, dict(removed=[], reason='change_budget', evidence=evidence)
    for row in plans:
        del result['nets'][row['net']]
    return result, dict(removed=plans, reason='observed_open_terminals', evidence=evidence)
