"""Append uniquely anchored raw-green geometry without changing existing nets."""
import copy
import math
from collections import Counter, defaultdict

import cv2
import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask, wire_mask_segments, observed_red_cores
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import collinear_coverage, colour_support, raw_colour_connected
from .raw_junction_disks import attached_junction_centre
from .segment import ink_mask


def _regions_at(labels, point):
    x, y = map(round, point)
    if not 0 <= x < labels.shape[1] or not 0 <= y < labels.shape[0]:
        return set()
    return set(map(int, np.unique(labels[max(0, y - 1):y + 2, max(0, x - 1):x + 2]))) - {0}


def straight_region_lines(lines,mask,labels,protected):
    """Remove raster-only cuts in wholly straight, continuous thin components."""
    from .topology import project
    groups=defaultdict(list);other=[]
    for line in lines:
        ids=[_regions_at(labels,p) for p in [line[0],np.mean(line,axis=0),line[1]]]
        if any(len(s)!=1 for s in ids) or len(set.union(*ids))!=1:other.append(line)
        else:groups[next(iter(ids[0]))].append(line)
    result=list(other)
    for region,parts in groups.items():
        if len(parts)<2:result.extend(parts);continue
        yy,xx=np.nonzero(labels==region);spans=[int(xx.max()-xx.min()),int(yy.max()-yy.min())]
        axis=int(spans[1]>spans[0]);along=yy if axis else xx;cross=xx if axis else yy
        line=([[float(np.median(cross)),float(along.min())],[float(np.median(cross)),float(along.max())]]
              if axis else [[float(along.min()),float(np.median(cross))],[float(along.max()),float(np.median(cross))]])
        if (min(spans)>4 or max(spans)<10 or
                any(project(p,line)[0]<=2 and min(math.dist(p,q) for q in line)>2 for p in protected) or
                not raw_colour_connected(mask,np.zeros_like(mask),line)):
            result.extend(parts)
        else:result.append(line)
    return result


def measured_resistor_anchors(output,rgb,boxes):
    """Anchor only existing endpoints matched to both complete resistor leads."""
    from .resistor_contact_geometry import rectangular_resistor_contacts
    candidates=[cid for cid,c in output['components'].items() if c['type']=='r']
    if len(candidates)>32:return {}
    result={};origin=rgb.shape[0]
    for cid in candidates:
        group=output['pins'].get(cid,{})
        if len(group)!=2:continue
        a,b,c,d=boxes[cid];cx,cy=(a+c)/2,(b+d)/2
        radius=max(c-a,d-b)+40
        left,top=max(0,math.floor(cx-radius)),max(0,math.floor(cy-radius))
        right,bottom=min(rgb.shape[1],math.ceil(cx+radius)),min(rgb.shape[0],math.ceil(cy+radius))
        crop=rgb[top:bottom,left:right]
        model=rectangular_resistor_contacts(crop,[cx-left,cy-top],
            [0,0,right-left,bottom-top],observed_body_walls=True)
        if model is None:continue
        body=[model['body_bbox'][0]+left,model['body_bbox'][1]+top,
              model['body_bbox'][2]+left,model['body_bbox'][3]+top]
        if any(other!=cid and min(body[2],box[2])>max(body[0],box[0]) and
               min(body[3],box[3])>max(body[1],box[1]) for other,box in boxes.items()):continue
        contacts=[dict(point=[v['point'][0]+left,v['point'][1]+top],
                       green_contact=[v['green_contact'][0]+left,v['green_contact'][1]+top])
                  for v in model['contacts']]
        choices={key:[i for i,v in enumerate(contacts) if math.dist(
            [p['point']['x'],origin-p['point']['y']],v['point'])<=3] for key,p in group.items()}
        if any(len(v)!=1 for v in choices.values()) or len({v[0] for v in choices.values()})!=2:continue
        for key,indices in choices.items():
            result[cid+'.'+key.removeprefix('pin_')]=dict(body_bbox=body,**contacts[indices[0]])
    return result


def supplement_green_wires(output, rgb, origin, *, junctions=None, texts=None, max_new=256, diagnostics=False,
                           raster_slots=False,straight_regions=False,resistor_anchors=False,measured_junctions=False):
    """No old edge edits, member moves, new components, or unproved X joins."""
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 0 <= max_new <= 1024:
        raise ValueError("Green supplement budget must be an integer in [0,1024]")
    if not isinstance(diagnostics, bool):
        raise ValueError('Green diagnostics mode must be boolean')
    if type(raster_slots) is not bool:
        raise ValueError('Green raster slots require boolean opt-in')
    if type(straight_regions) is not bool:
        raise ValueError('Straight green regions require boolean opt-in')
    if type(resistor_anchors) is not bool:
        raise ValueError('Measured resistor anchors require boolean opt-in')
    if type(measured_junctions) is not bool:
        raise ValueError('Measured green junctions require boolean opt-in')
    from .colour_role_wires import raster_slot_match
    def matches(point,slot):
        return math.dist(point,slot['point'])<=3 or (raster_slots and raster_slot_match(point,slot))
    result = copy.deepcopy(output)
    report = {"added": [], "rejected": {}}
    if diagnostics:
        report.update(segment_rejections=[], pin_rejections=[])
    if junctions is None or texts is None:
        report["rejected"] = {"missing_current_context": 1}
        return result, report
    components = output["components"]
    boxes = {cid: [c["bbox"][0], origin - c["bbox"][3], c["bbox"][2], origin - c["bbox"][1]]
             for cid, c in components.items()}
    cores = observed_red_cores(rgb, [boxes[cid] for cid, c in components.items() if c["type"] == "box"])
    raw_green, _ = green_wire_mask(rgb)
    glyph_ink = ink_mask(rgb, 60) > 0
    green_texts = []
    for text in texts:
        a, b, c, d = text["bbox"]
        area = (slice(max(0, math.floor(b)), min(rgb.shape[0], math.ceil(d))),
                slice(max(0, math.floor(a)), min(rgb.shape[1], math.ceil(c))))
        if int(raw_green[area].sum()) > .5 * int(glyph_ink[area].sum()):
            green_texts.append(list(text["bbox"]))
    blocked = [*cores, *green_texts]
    nodes = [{**j, "point": list(j["point"]) if isinstance(j["point"], (list, tuple)) else
              [j["point"]["x"], j["point"]["y"]]} for j in junctions]
    red = _red_mask(rgb)
    typed = np.zeros_like(raw_green)
    typed_centres = []
    if any(n.get("connected") is True for n in nodes):
        radii = cv2.distanceTransform(red.astype(np.uint8), cv2.DIST_L2, 5)
        for node in nodes:
            if node.get("connected") is not True:
                continue
            proof = attached_junction_centre(red, raw_green, node["point"], radii=radii)
            if proof is None or math.dist(proof["point"], node["point"]) > 2:
                continue
            x, y = map(round, proof["point"])
            radius = math.ceil(proof["core_radius"]) + 1
            a, b, c, d = max(0, x - radius), max(0, y - radius), min(rgb.shape[1], x + radius + 1), min(rgb.shape[0], y + radius + 1)
            yy, xx = np.mgrid[b:d, a:c]
            typed[b:d, a:c] |= red[b:d, a:c] & ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2)
            typed_centres.append(proof["point"])
    raw_green, green = green_wire_mask(rgb, blocked, verified_pixels=typed)
    if measured_junctions:
        from .measured_green_junctions import observe_green_junctions
        observed=observe_green_junctions(green & raw_green)
        added_nodes=[]
        for node in observed['nodes']:
            if node['connected'] is not True:continue
            # Preserve the current explicit verdict, including negative X nodes.
            if any(math.dist(n['point'],node['point'])<=2 for n in nodes):continue
            nodes.append(node);added_nodes.append(node)
        report['measured_green_junctions']=dict(added=added_nodes,
            width_corrections=len(observed['width_corrections']),network_members_changed=False)
    layer = wire_mask_segments(green, elongated_only=True)
    if diagnostics:
        report['potential_crossings'] = layer['potential_crossings']
    _, labels = cv2.connectedComponents(green.astype(np.uint8), connectivity=8)
    p = rgb.astype(np.int16)
    ink = (np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2] + 25) & (p.max(axis=2) - p.min(axis=2) > 25)
    blank = np.zeros_like(ink)
    pins = {cid + "." + key.removeprefix("pin_"): (cid, pin,
            [pin["point"]["x"], origin - pin["point"]["y"]])
            for cid, group in output["pins"].items() for key, pin in group.items()}
    owners = defaultdict(set)
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net["hyperGraph"], components):
            owners[ref].add(nid)
    region_nets, verified = defaultdict(set), defaultdict(list)
    forbidden, rejected = set(), Counter()
    forbidden_reasons = defaultdict(set)
    slots = {cid: lead_slots({"bbox": boxes[cid]}, red, require_complete=True)
             for cid, c in components.items() if c["type"] == "box"}
    passive_anchors=measured_resistor_anchors(output,rgb,boxes) if resistor_anchors else {}
    if resistor_anchors:report['measured_resistor_anchors']=passive_anchors
    for ref, (cid, pin, point) in pins.items():
        regions = _regions_at(labels, point)
        if not regions and ref in passive_anchors:
            regions=_regions_at(labels,passive_anchors[ref]['green_contact'])
        if not regions:
            continue
        if len(regions) != 1 or len(owners[ref]) != 1:
            forbidden.update(regions)
            if diagnostics:
                for region in regions:
                    forbidden_reasons[region].add('ambiguous_or_unowned_pin:'+ref)
            rejected["ambiguous_or_unowned_pin"] += 1
            continue
        region = next(iter(regions))
        region_nets[region].update(owners[ref])
        name = pin.get("pinname")
        if not isinstance(name, str) or name.upper().replace(" ", "") in {"", "NC", "N/C", "DNC", "NO_CONNECT"}:
            forbidden.add(region)
            if diagnostics:
                forbidden_reasons[region].add('no_connect_or_unlabelled_pin:'+ref)
            rejected["no_connect_or_unlabelled_pin"] += 1
            continue
        if components[cid]["type"] != "box":
            if ref in passive_anchors and _regions_at(labels,passive_anchors[ref]['green_contact'])=={region}:
                verified[region].append(ref)
            continue
        choices = [s for s in slots[cid] if matches(point,s)]
        if len(choices) != 1 or sum(matches(q, choices[0])
                                   for other, _, q in pins.values() if other == cid) != 1:
            rejected["unproven_unique_complete_lead"] += 1
            if diagnostics:
                report['pin_rejections'].append(dict(pin=ref, point=point, region=region,
                                                      reason='unproven_unique_complete_lead', complete_slots=choices))
            continue
        face = body_end(point, boxes[cid])
        if face is None:
            continue
        support = colour_support(red, green, [face, point])
        if (support["red_support"] is not None and support["red_support"] >= .5
                and raw_colour_connected(ink, blank, [face, point])):
            verified[region].append(ref)
    edges = []
    for nid, net in output["nets"].items():
        for edge in net["edges"].values():
            line = [[v["x"], origin - v["y"]] for v in edge]
            edges.append(line)
            for point in np.linspace(*line, max(2, math.ceil(math.dist(*line)) + 1)):
                for region in _regions_at(labels, point):
                    region_nets[region].add(nid)
    for node in nodes:
        if node.get("connected") is False:
            regions = _regions_at(labels, node["point"])
            forbidden.update(regions)
            if diagnostics:
                for region in regions:
                    forbidden_reasons[region].add('explicit_false_node:'+str(node['point']))
    for crossing in layer["potential_crossings"]:
        if crossing["kind"] == "interior_x" and not any(
                n.get("connected") is True and math.dist(n["point"], crossing["point"]) <= 2 for n in nodes):
            regions = _regions_at(labels, crossing["point"])
            forbidden.update(regions)
            if diagnostics:
                for region in regions:
                    forbidden_reasons[region].add('unresolved_interior_crossing:'+str(crossing['point']))
            rejected["unresolved_interior_crossing"] += 1
    def reject_segment(reason, line, region=None):
        rejected[reason] += 1
        if diagnostics:
            report['segment_rejections'].append(dict(segment=line, reason=reason, region=region,
                region_nets=sorted(region_nets[region]) if region is not None else [],
                verified_refs=list(verified[region]) if region is not None else [],
                forbidden_reasons=sorted(forbidden_reasons[region]) if region is not None else []))
    plans = []
    candidate_lines=layer['segments']
    if straight_regions:
        candidate_lines=straight_region_lines(candidate_lines,green,labels,
            [*(q for _,_,q in pins.values()),*(n['point'] for n in nodes)])
    for line in candidate_lines:
        artificial_end = False
        for x, y in line:
            x, y = round(x), round(y)
            area = (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2))
            if (raw_green[area] & ~green[area]).any():
                artificial_end = True
        if artificial_end:
            reject_segment('endpoint_created_by_context_mask', line)
            continue
        if any(not raw_green[round(y), round(x)] and
               not any(math.dist([x, y], centre) <= 1.5 for centre in typed_centres)
               for x, y in line):
            reject_segment('endpoint_inside_symbol_or_node_rim', line)
            continue
        regions = [_regions_at(labels, point) for point in (line[0], np.mean(line, axis=0), line[1])]
        if any(len(r) != 1 for r in regions) or len(set.union(*regions)) != 1:
            reject_segment('ambiguous_segment_region', line)
            continue
        region = next(iter(regions[0]))
        if region in forbidden or len(region_nets[region]) != 1 or not verified[region]:
            reject_segment('unproven_or_conflicting_region_owner', line, region)
            continue
        if collinear_coverage(line, edges) > 0:
            reject_segment('overlaps_existing_geometry', line, region)
            continue
        plans.append({"net": next(iter(region_nets[region])), "segment": line,
                      "region": region, "verified_refs": verified[region]})
    if len(plans) > max_new:
        report["rejected"] = {**dict(rejected), "budget_exceeded": len(plans)}
        return result, report
    for row in plans:
        target = result["nets"][row["net"]]["edges"]
        index = 1
        while "edge_" + str(index) in target:
            index += 1
        eid = "edge_" + str(index)
        target[eid] = [{"x": float(x), "y": float(origin - y)} for x, y in row["segment"]]
        report["added"].append({**row, "edge": eid})
    report["rejected"] = dict(rejected)
    return result, report


def recover_same_net_green_gaps(doc, rgb, origin):
    """Append observed geometry between two exclusive, same-net anchors."""
    from .topology import project, segment_hits

    height = len(rgb)
    if origin != height or not doc['nets']:
        return doc, []
    raw, _ = green_wire_mask(rgb)
    observed = wire_mask_segments(raw, elongated_only=True)['segments']
    lines = {nid: [[(p['x'], height-p['y']) for p in edge] for edge in n['edges'].values()]
             for nid, n in doc['nets'].items()}
    points = {cid+'.'+key.removeprefix('pin_'): (p['point']['x'], height-p['point']['y'])
              for cid, group in doc['pins'].items() for key,p in group.items()}
    pins = {nid: [points[ref] for ref in parse_hypergraph(n['hyperGraph'],doc['components']) if ref in points]
            for nid,n in doc['nets'].items()}
    existing = [edge for edges in lines.values() for edge in edges]
    result = doc
    records = []
    for edge in observed:
        if math.dist(*edge) < 7 or collinear_coverage(edge, existing, tolerance=3) > 0:
            continue
        owners = [{nid for nid, edges in lines.items()
                   if any(project(p, e)[0] <= 3 for e in edges)
                   or any(math.dist(p,q) <= 3 for q in pins[nid])} for p in edge]
        if owners[0] != owners[1] or len(owners[0]) != 1:
            continue
        nid, = owners[0]
        if any(segment_hits(edge, other) for key, edges in lines.items() if key != nid for other in edges):
            continue
        if any(project(pin, edge)[0] <= 3 for key, group in pins.items()
               if key != nid for pin in group):
            continue
        # Reject a wire through a recognized body, including a green outline.
        if any(any(a <= x <= c and b <= height-y <= d for x,y in np.linspace(*edge,9)[1:-1])
               for item in doc['components'].values() for a,b,c,d in [item['bbox']]):
            continue
        if not records:
            result = copy.deepcopy(doc)
        out = result['nets'][nid]['edges']
        index = len(out)+1
        while f'edge_{index}' in out:
            index += 1
        out[f'edge_{index}'] = [dict(x=x,y=height-y) for x,y in edge]
        existing.append(edge)
        records.append(dict(net=nid, segment=edge))
    return result, records
