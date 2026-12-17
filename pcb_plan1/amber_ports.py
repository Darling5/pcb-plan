"""Bounded literal port recognition and conservative physical-network additions."""
import copy
import math

import cv2
import numpy as np

from .amber_port_geometry import amber_mask, glyph_candidates, label_window
from .amber_port_shapes import classify_port_outline
from .edarace_bridge import parse_hypergraph
from .gray_net_labels import valid_label
from .green_wire_layer import green_wire_mask, wire_mask_segments
from .topology import project
from .visible_ic_pins import _overlined_name


def observed_port_name(label, patch, side):
    """Preserve a detached visible inversion bar after literal OCR consensus."""
    if patch.shape[0] > patch.shape[1]:
        patch = np.ascontiguousarray(np.rot90(patch, 3 if side == 'bottom' else 1))
    height, width = patch.shape[:2]
    mask = amber_mask(patch)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if any(w >= .9*width and h >= .9*height for _, _, w, h, _ in stats[1:]):
        return label
    ink = np.pad(mask, 4)
    return _overlined_name(label, [4, 4, width+4, height+4], ink)


def observe_ports(rgb, ocr, max_glyphs=64, semantic_identifiers=False):
    rows = glyph_candidates(rgb)
    report = dict(candidates=len(rows), proposals=[], rejected=[], budget_exceeded=False)
    if len(rows) > max_glyphs:
        report['budget_exceeded'] = True
        return report
    if not rows:
        return report
    engine = ocr.engine
    state = {k: getattr(engine, k) for k in ('use_det', 'use_cls', 'use_rec')}
    try:
        for row in rows:
            shape = classify_port_outline(rgb, row)
            if shape['type'] is None:
                continue
            patch, bounds = label_window(rgb, row)
            points = cv2.findNonZero(amber_mask(patch).astype(np.uint8))
            if points is None:
                continue
            x, y, w, h = cv2.boundingRect(points)
            side = row['contact']['side']
            complete = ((side == 'left' or x > 0) and (side == 'right' or x+w < patch.shape[1])
                        and (side == 'top' or y > 0) and (side == 'bottom' or y+h < patch.shape[0]))
            if not complete:
                report['rejected'].append(dict(glyph=row['bbox'], reason='clipped_text'))
                continue
            text_box = [bounds[0]+x, bounds[1]+y, bounds[0]+x+w, bounds[1]+y+h]
            tight_text = patch[y:y+h, x:x+w]
            patch = patch[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
            if patch.shape[0] > patch.shape[1]:
                patch = np.ascontiguousarray(np.rot90(patch, 3 if side == 'bottom' else 1))
            readings = []
            for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
                view = cv2.resize(patch, None, fx=4, fy=4, interpolation=mode)
                result = engine(cv2.cvtColor(view, cv2.COLOR_RGB2BGR), use_det=False, use_cls=False, use_rec=True)
                words, scores = getattr(result, 'txts', None), getattr(result, 'scores', None)
                readings.append(dict(text=str(words[0]), score=float(scores[0]))
                    if words is not None and scores is not None and len(words) == len(scores) == 1 else None)
            if not all(r and math.isfinite(r['score']) and .9 <= r['score'] <= 1 for r in readings):
                continue
            label = readings[0]['text']
            if label != readings[1]['text'] or not valid_label(label):
                continue
            literal_label = label
            semantic_changes = []
            if semantic_identifiers:
                from .identifier_semantics import resolve_identifier
                label, semantic_changes = resolve_identifier(label)
            label = observed_port_name(label, tight_text, side)
            a, b, c, d = row['bbox']
            report['proposals'].append(dict(label=label, type=shape['type'], contact=row['contact'],
                glyph_bbox=row['bbox'], text_bbox=text_box, readings=readings,
                literal_label=literal_label, semantic_changes=semantic_changes,
                bbox=[min(a, text_box[0]), min(b, text_box[1]), max(c, text_box[2]), max(d, text_box[3])]))
    finally:
        engine.update_params(**state)
    return report


def recover_amber_ports(output, perception, rgb, ocr, topology, y_origin, semantic_identifiers=False,
                        *,additional_observation=None,observe_original=True):
    report = dict(additions=[], unresolved=[], aliases_merged=False)
    try:
        if type(observe_original) is not bool:raise ValueError('Explicit original port observation mode required')
        observed = (observe_ports(rgb, ocr, semantic_identifiers=semantic_identifiers) if observe_original else
                    dict(candidates=0,proposals=[],rejected=[],budget_exceeded=False))
        if additional_observation is not None:
            extra=additional_observation.get('proposals')
            if not isinstance(extra,list) or len(extra)>128:
                raise ValueError('Bounded additional gray port observations required')
            observed=copy.deepcopy(observed)
            observed['proposals'].extend(copy.deepcopy(extra))
            observed['additional_gray_count']=len(extra)
    except Exception as error:
        report.update(error_type=type(error).__name__, transaction_aborted=True)
        return output, report
    report['observation'] = observed
    if not observed['proposals']:
        return output, report
    result = copy.deepcopy(output)
    box_origin = rgb.shape[0] if topology.get('box_y_mode', 'continuous') == 'continuous' else rgb.shape[0]-1
    added = {}
    for row in sorted(observed['proposals'], key=lambda r: (r['contact']['point'][1], r['contact']['point'][0])):
        x, y = row['contact']['point']
        duplicate = any(c['type'].startswith('net_') and any(math.dist([x, y],
            [p['point']['x'], y_origin-p['point']['y']]) <= 3 for p in result['pins'].get(cid, {}).values())
            for cid, c in result['components'].items())
        if duplicate:
            continue
        cid, suffix = row['label'], 1
        while cid in result['components']:
            suffix += 1
            cid = row['label']+'_'+str(suffix)
        a, b, c, d = row['bbox']
        result['components'][cid] = dict(name=cid, type=row['type'], value=row['label'],
                                         bbox=[a, box_origin-d, c, box_origin-b])
        result['pins'][cid] = {'pin_1': dict(pinname=row['label'], point=dict(x=x, y=y_origin-y))}
        added[cid+'.1'] = row
        report['additions'].append(dict(component=cid, label=row['label'], type=row['type']))
    if not added:
        return output, report
    owners = {}
    for nid, net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph'], output['components']):
            owners.setdefault(ref, set()).add(nid)
    green, _ = green_wire_mask(rgb)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(green.astype(np.uint8), connectivity=8)
    ambiguous = set()
    def pixel_labels(point):
        x, y = map(round, point)
        if not 1 <= x < labels.shape[1]-1 or not 1 <= y < labels.shape[0]-1:
            return set()
        return set(map(int, np.unique(labels[y-1:y+2, x-1:x+2])))-{0}
    for crossing in wire_mask_segments(green)['potential_crossings']:
        if crossing['kind'] == 'interior_x':
            if not any(j.get('connected') is True and math.dist(j['point'], crossing['point']) <= 2
                       for j in perception.get('junctions', [])):
                ambiguous.update(pixel_labels(crossing['point']))
    # Ownership must be witnessed at old terminal pixels, not inferred from a
    # drawn edge whose net may already cross an unrecognized component body.
    pixel_owners = {}
    for cid, group in output['pins'].items():
        for key, pin in group.items():
            ref = cid+'.'+key.removeprefix('pin_')
            components = pixel_labels([pin['point']['x'], y_origin-pin['point']['y']])
            if len(components) == 1:
                component = next(iter(components))
                pixel_owners.setdefault(component, set()).update(owners.get(ref, set()))
    regions = {}
    for ref, row in added.items():
        delta = {'left': [-1, 0], 'right': [1, 0], 'top': [0, -1], 'bottom': [0, 1]}[row['contact']['side']]
        components = pixel_labels([row['contact']['point'][i]+2*delta[i] for i in (0, 1)])
        if len(components) == 1:
            regions.setdefault(next(iter(components)), []).append(ref)
    report['raw_regions'] = []
    new_edges_total = 0
    assigned = set()
    # A distant crossing or a pre-existing split must not erase a directly
    # observed local attachment. Require BOTH an exact local edge owner and
    # a terminal of that owner witnessed in the raw component.
    report['local_contacts'] = []
    for component, refs in regions.items():
        anchors = pixel_owners.get(component, set())
        for ref in refs:
            row = added[ref]
            delta = {'left': [-1, 0], 'right': [1, 0], 'top': [0, -1], 'bottom': [0, 1]}[row['contact']['side']]
            probe = [row['contact']['point'][i]+2*delta[i] for i in (0, 1)]
            local = {nid for nid, net in output['nets'].items() for edge in net['edges'].values()
                     if project(probe, [[p['x'], y_origin-p['y']] for p in edge])[0] <= 1}
            if len(local) == 1 and local <= anchors:
                nid = next(iter(local))
                previous = parse_hypergraph(result['nets'][nid]['hyperGraph'], result['components'])
                result['nets'][nid]['hyperGraph'] = '('+','.join(previous+[ref])+')'
                assigned.add(ref)
                report['local_contacts'].append(dict(ref=ref, net=nid))
    def new_net(refs, edges):
        index = len(result['nets'])+1
        while 'NET_'+str(index).zfill(4) in result['nets']:
            index += 1
        result['nets']['NET_'+str(index).zfill(4)] = dict(hyperGraph='('+','.join(sorted(refs))+')', edges=edges)
    for component, new in sorted(regions.items()):
        new = [ref for ref in new if ref not in assigned]
        if not new:
            continue
        anchors = pixel_owners.get(component, set())
        report['raw_regions'].append(dict(component=component, refs=sorted(new),
                                         old_nets=sorted(anchors), ambiguous_crossing=component in ambiguous))
        if component in ambiguous:
            continue
        if len(anchors) == 1:
            nid = next(iter(anchors))
            previous = parse_hypergraph(result['nets'][nid]['hyperGraph'], result['components'])
            result['nets'][nid]['hyperGraph'] = '('+','.join(previous+sorted(new))+')'
            assigned.update(new)
        elif not anchors:
            x, y, w, h, _ = stats[component]
            mask = np.pad(labels[y:y+h, x:x+w] == component, 4)
            geometry = wire_mask_segments(mask)['segments']
            new_edges_total += len(geometry)
            if new_edges_total > 256:
                report.update(transaction_aborted=True, reason='new_wire_budget_exceeded', additions=[])
                return output, report
            if geometry:
                edges = {'edge_'+str(i+1): [dict(x=float(p[0]+x-4), y=float(y_origin-(p[1]+y-4)))
                                           for p in edge] for i, edge in enumerate(geometry)}
                new_net(new, edges)
                assigned.update(new)
    for ref in sorted(added.keys()-assigned):
        new_net([ref], {})
        report['unresolved'].append(ref)
    report.update(components_added=len(added), ports_with_physical_region=len(assigned))
    return result, report
