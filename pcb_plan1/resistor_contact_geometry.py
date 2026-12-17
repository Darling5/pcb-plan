"""Measure owned rectangular resistor leads without assigning pin identities."""
import math
import copy
from collections import Counter

import cv2
import numpy as np

from .hollow_led_geometry import short_ink_transition
from .power import _red_mask


def _isolated_body_walls(red, green, box, horizontal):
    """Measure the walls outside a rectangular hole; reject attached branches."""
    a, b, c, d = box
    mask, wires = (red.T, green.T) if horizontal else (red, green)
    lo, hi = (a, c) if horizontal else (b, d)
    sides = (b, d) if horizontal else (a, c)
    for along in range(lo + 3, hi - 3):
        for boundary, direction in zip(sides, (-1, 1)):
            start = boundary if direction < 0 else boundary - 1
            thickness = 0
            for offset in range(6):
                cross = start + direction * offset
                if not (0 <= along < mask.shape[0] and 0 <= cross < mask.shape[1]):
                    return False
                if not mask[along, cross]:
                    if wires[along, cross]:
                        return False
                    break
                thickness += 1
            if not 1 <= thickness <= 5:
                return False
    return True


def _observed_axis_faces(red, green, box, horizontal):
    """Locate both closed faces away from the central lead, without filling ink."""
    a, b, c, d = box
    mask, wires = (red.T, green.T) if horizontal else (red, green)
    ends = (a, c) if horizontal else (b, d)
    lo, hi = (b, d) if horizontal else (a, c)
    probes = [round(lo + (hi - lo - 1) * fraction) for fraction in (.25, .75)]
    faces = []
    for boundary, direction in zip(ends, (-1, 1)):
        measured = []
        for cross in probes:
            start = boundary if direction < 0 else boundary - 1
            thickness = 0
            for offset in range(6):
                along = start + direction * offset
                if not (0 <= along < mask.shape[0] and 0 <= cross < mask.shape[1]):
                    return None
                if not mask[along, cross]:
                    if wires[along, cross]:
                        return None
                    break
                thickness += 1
            if not 1 <= thickness <= 5:
                return None
            measured.append(start + direction * (thickness - 1))
        if abs(measured[0] - measured[1]) > 1:
            return None
        faces.append(min(measured) if direction < 0 else max(measured))
    return faces


def rectangular_resistor_contacts(rgb, centre, search_box, *, allow_dark_red=False,
                                  observed_body_walls=False, allow_partial=False):
    if not isinstance(allow_dark_red, bool):
        raise ValueError('Dark red resistor mode must be boolean')
    if not isinstance(observed_body_walls, bool):
        raise ValueError('Observed body walls mode must be boolean')
    if type(allow_partial) is not bool:
        raise ValueError('Partial contact observation mode must be boolean')
    if allow_partial and not observed_body_walls:
        raise ValueError('Partial contact observations require measured body walls')
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    if allow_dark_red:
        red = ((pixels[:, :, 0] > pixels[:, :, 1] + 25) &
               (pixels[:, :, 0] > pixels[:, :, 2] + 20) & (pixels[:, :, 0] > 60))
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    height, width = red.shape
    left, top = max(0, math.floor(search_box[0])), max(0, math.floor(search_box[1]))
    right, bottom = min(width, math.ceil(search_box[2])), min(height, math.ceil(search_box[3]))
    if right <= left or bottom <= top:
        return None
    contours, hierarchy = cv2.findContours(red[top:bottom, left:right].astype(np.uint8),
                                          cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    candidates = []
    for i, contour in enumerate(contours):
        parent = hierarchy[0][i][3]
        if parent < 0:
            continue
        polygon = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 6 or not 1.5 <= max(w, h) / min(w, h) <= 8:
            continue
        if cv2.contourArea(contour) < .75 * (w - 1) * (h - 1):
            continue
        corners = [(x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)]
        if any(min(math.dist(p[0], c) for c in corners) > 2 for p in polygon):
            continue
        a, b, c, d = left + x, top + y, left + x + w, top + y + h
        if not (a <= centre[0] < c and b <= centre[1] < d):
            continue
        px, py, pw, ph = cv2.boundingRect(contours[parent])
        if px <= 0 or py <= 0 or px + pw >= right - left or py + ph >= bottom - top:
            continue
        if green[max(0, b - 1):min(height, d + 1), max(0, a - 1):min(width, c + 1)].any():
            continue
        horizontal = w > h
        if horizontal:
            side_pixels = [(xx, yy) for xx in range(a + 3, c - 3)
                           for yy in (b - 3, d + 2)]
        else:
            side_pixels = [(xx, yy) for yy in range(b + 3, d - 3)
                           for xx in (a - 3, c + 2)]
        if observed_body_walls:
            isolated = _isolated_body_walls(red, green, [a, b, c, d], horizontal)
        else:
            isolated = not any(0 <= xx < width and 0 <= yy < height and red[yy, xx]
                               for xx, yy in side_pixels)
        if not isolated:
            continue
        axis = (b + d - 1) / 2 if horizontal else (a + c - 1) / 2
        starts = (a, c - 1) if horizontal else (b, d - 1)
        if observed_body_walls:
            starts = _observed_axis_faces(red, green, [a, b, c, d], horizontal)
            if starts is None:
                continue

        def point(along, across=axis):
            return [float(along), float(across)] if horizontal else [float(across), float(along)]

        def hit(mask, along, across=axis):
            xx, yy = map(round, point(along, across))
            return 0 <= xx < width and 0 <= yy < height and bool(mask[yy, xx])

        contacts = []
        for start, direction in zip(starts, (-1, 1)):
            last = None
            for offset in range(3 * max(w, h)):
                along = start + direction * offset
                if not any(hit(red, along, axis + shift) for shift in (-1, 0, 1)):
                    break
                # A lead cannot silently pass a second body or a thick red junction.
                if offset >= 3 and sum(hit(red, along, axis + shift)
                                       for shift in range(-4, 5)) > 5:
                    last = None
                    break
                last = along
            else:
                last = None
            if last is None or abs(last - start) < 3:
                if allow_partial:
                    continue
                break
            end = point(last)
            exits = [point(last + direction * step, axis + across)
                     for step in (1, 2, 3) for across in (-1, 0, 1)
                     if hit(green, last + direction * step, axis + across)]
            exits = [p for p in exits if short_ink_transition(rgb, end, p)]
            if not exits:
                if allow_partial:
                    continue
                break
            contacts.append({"point": end, "green_contact": min(exits, key=lambda p: math.dist(end, p)),
                             "lead_pixels": abs(last - start) + 1})
        if len(contacts) == 2 or allow_partial and len(contacts) == 1:
            candidates.append({"kind": ("rectangular_resistor_contacts" if len(contacts)==2 else
                                         "rectangular_resistor_partial_contact_observation"), "body_bbox": [a, b, c, d],
                               "coordinate_system": "image_top_left", "orientation": "h" if horizontal else "v",
                               "contacts": contacts, "pin_identity_verified": False,
                               **({'complete_contact_count':len(contacts),
                                   'prediction_mutation_authorized':False} if allow_partial else {})})
    return candidates[0] if len(candidates) == 1 else None


def plan_resistor_contacts(rgb, detections, junctions):
    """Preserve existing pin identity and require exclusive body/lead ownership."""
    from .topology import project
    from .wire_refinement import contact_colour_supported

    report = {"updates": [], "rejected": [], "preserved": []}
    if junctions is None:
        report["rejected"].append({"reason": "missing_junction_snapshot"})
        return report
    counts = Counter(d["designator"] for d in detections)
    barriers = [j["point"] for j in junctions if j.get("connected") is False]
    known = [(d["designator"], pin["point"]) for d in detections for pin in d.get("pins", [])]
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    alternative_models=None
    for item in detections:
        cid, old = item["designator"], item.get("pins", [])
        if item["type"] != "r" or counts[cid] != 1 or len(old) != 2:
            continue
        if len({str(p["number"]) for p in old}) != 2:
            continue
        a, b, c, d = item["bbox"]
        centre = item.get("centre", [(a + c) / 2, (b + d) / 2])
        radius = 2 * max(c - a, d - b)
        model = rectangular_resistor_contacts(rgb, centre,
                    [centre[0] - radius, centre[1] - radius, centre[0] + radius, centre[1] + radius])
        alternative=False
        if model is None and item.get('visible_passive_pins') is not True:
            from .small_reference_words import measured_reference_bounds
            if measured_reference_bounds(item.get('text_anchor'),cid) is not None:
                supported_before=[]
                for pin in old:
                    x,y=pin['point'];outward=[2*x-centre[0],2*y-centre[1]]
                    px,py=round(x),round(y)
                    ink_at_pin=(0<=px<red.shape[1] and 0<=py<red.shape[0] and
                                (red[py,px] or green[py,px]))
                    supported_before.append(ink_at_pin or contact_colour_supported(red,green,
                        {'x':x,'y':rgb.shape[0]-y},{'x':outward[0],'y':rgb.shape[0]-outward[1]},rgb.shape[0]))
                if not any(supported_before):
                    from .small_resistor_recovery import small_resistor_models
                    from .owned_resistor_alternatives import owned_resistor_alternative
                    if alternative_models is None:alternative_models=small_resistor_models(rgb)
                    model=owned_resistor_alternative(item,alternative_models)
                    alternative=model is not None
        if model is None:
            continue
        a, b, c, d = model["body_bbox"]
        if any(other["designator"] != cid and
               min(c, other["bbox"][2]) > max(a, other["bbox"][0]) and
               min(d, other["bbox"][3]) > max(b, other["bbox"][1]) for other in detections):
            report["rejected"].append({"component": cid, "reason": "body_has_other_owner"})
            continue
        axis = 0 if model["orientation"] == "h" else 1
        middle = (model["contacts"][0]["point"][axis] + model["contacts"][1]["point"][axis]) / 2
        ordered = sorted(old, key=lambda p: p["point"][axis])
        cross = model["contacts"][0]["point"][1 - axis]
        if (not ordered[0]["point"][axis] < middle < ordered[1]["point"][axis] or
                not alternative and any(abs(p["point"][1 - axis] - cross) > (d - b if axis == 0 else c - a) / 2
                    for p in ordered)):
            report["rejected"].append({"component": cid, "reason": "ambiguous_existing_pin_sides"})
            continue
        segments = []
        for contact, side in zip(model["contacts"], (a if axis == 0 else b, c - 1 if axis == 0 else d - 1)):
            body = list(contact["point"])
            body[axis] = side
            segments.append([body, contact["point"]])
        if any(project(q, segment)[0] <= 2 for q in barriers for segment in segments):
            report["rejected"].append({"component": cid, "reason": "explicit_disconnection"})
            continue
        if any(owner != cid and project(point, segment)[0] <= 2
               for owner, point in known for segment in segments):
            report["rejected"].append({"component": cid, "reason": "lead_has_other_pin"})
            continue
        points, preserved = {}, []
        for pin, contact in zip(ordered, model["contacts"]):
            x, y = pin["point"]
            origin = rgb.shape[0]
            outward = [2 * x - centre[0], 2 * y - centre[1]]
            supported = contact_colour_supported(red, green,
                {"x": x, "y": origin - y},
                {"x": outward[0], "y": origin - outward[1]}, origin)
            number = str(pin["number"])
            points[number] = list(pin["point"] if supported else contact["point"])
            if supported:
                preserved.append(number)
        if len(preserved) == 2:
            report["preserved"].append(cid)
            continue
        report["updates"].append({"component": cid, "evidence": model,
            "points": points, "preserved_pin_numbers": preserved, "lead_segments": segments})
        if alternative:
            report['updates'][-1].update(body_bbox=list(model['body_bbox']),
                regions=[[a-3,b-3,c+3,d+3]],geometry_source='measured_shape_alternative')
    conflicts=set()
    for i,first in enumerate(report['updates']):
        a,b,c,d=first['evidence']['body_bbox']
        for j,second in enumerate(report['updates'][i+1:],i+1):
            x,y,z,w=second['evidence']['body_bbox']
            if max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))>.5*min((c-a)*(d-b),(z-x)*(w-y)):
                conflicts.update((i,j))
    for index in sorted(conflicts):report['rejected'].append(dict(
        component=report['updates'][index]['component'],reason='competing_owned_resistor_body'))
    report['updates']=[r for i,r in enumerate(report['updates']) if i not in conflicts]
    return report


def rebuild_resistor_contacts(rgb, texts, detections, components, pins, pin_points, boxes,
                              baseline, wire_settings, extraction_options, topology_settings):
    review = plan_resistor_contacts(rgb, detections, baseline["junctions"])
    return rebuild_contact_points(rgb, texts, detections, components, pins, pin_points, boxes,
                                  baseline, wire_settings, extraction_options, topology_settings, review)


def rebuild_contact_points(rgb, texts, detections, components, pins, pin_points, boxes,
                           baseline, wire_settings, extraction_options, topology_settings, review,
                           *, preserve_all_members=False):
    """Re-extract authorized point changes atomically, protecting unrelated nets."""
    from .topology import build_graph, project
    from .triangle_contacts import _partition_preserved
    from .wire import extract_segments

    review["committed"] = []
    unchanged = {"detections": detections, "pins": pins, "pin_points": pin_points,
                 "extraction": baseline, "report": review,'boxes':boxes}
    updates = {row["component"]: row for row in review["updates"]}
    if not updates:
        return unchanged
    trial_detections, trial_pins = copy.deepcopy(detections), copy.deepcopy(pins)
    trial_points, movable = list(pin_points), set()
    flat = [(item, pin) for item in trial_detections for pin in item.get("pins", [])]
    if len(flat) != len(pin_points):
        raise ValueError("Contact source pin count changed")
    for i, (item, pin) in enumerate(flat):
        cid, number = item["designator"], str(pin["number"])
        if cid in updates:
            point = updates[cid]["points"][number]
            changed = list(pin["point"]) != point
            pin["point"] = list(point)
            trial_points[i] = tuple(point)
            trial_pins[cid]["pin_" + number]["point"] = {"x": point[0], "y": point[1]}
            if changed:
                movable.add(cid + "." + number)
    options = dict(extraction_options)
    regions = [region for row in updates.values() for region in row.get("regions", [])]
    if regions:
        options["owned_regions"] = [*options.get("owned_regions", []), *regions]
    trial_boxes=copy.deepcopy(boxes)
    for item in detections:
        update=updates.get(item['designator'],{})
        if update.get('geometry_source')!='measured_shape_alternative':continue
        previous=item.get('wire_bbox',item['bbox'])
        matches=[i for i,box in enumerate(trial_boxes) if len(box)==len(previous) and
                 all(abs(a-b)<=1e-6 for a,b in zip(box,previous))]
        if len(matches)!=1:
            review['rejected'].append(dict(component=item['designator'],reason='nonunique_source_body_box'))
            return unchanged
        trial_boxes[matches[0]]=list(update['body_bbox'])
    trial = extract_segments(rgb, texts, trial_boxes, trial_points, wire_settings, **options)
    barriers = [j["point"] for j in trial["junctions"] if j.get("connected") is False]
    if any(project(q, segment)[0] <= 2 for q in barriers
           for row in updates.values() for segment in row["lead_segments"]):
        review["rejected"].append({"reason": "post_extraction_disconnection"})
        return unchanged

    def graph(extraction, observed):
        lines = lambda key: [[[float(x), float(y)] for x, y in segment]
                              for segment in extraction[key]]
        return build_graph({"coordinate_system": "image_top_left",
            "image_size": [rgb.shape[1], rgb.shape[0]], "components": components, "pins": observed,
            "wires": lines("segments"), "connectors": lines("connectors"),
            "junctions": extraction["junctions"], "logical_groups": []}, **topology_settings)[0]

    if not _partition_preserved(graph(baseline, pins), graph(trial, trial_pins),
                                 set() if preserve_all_members else movable):
        review["rejected"].append({"reason": "protected_pin_partition_changed"})
        return unchanged
    review["committed"] = list(updates)
    for item in trial_detections:
        update=updates.get(item['designator'],{})
        if update.get('geometry_source')=='measured_shape_alternative':
            box=list(update['body_bbox']);item['bbox']=box;item['output_bbox']=list(box)
            item['centre']=[(box[0]+box[2])/2,(box[1]+box[3])/2]
            item['visible_passive_pins']=True
            item['small_owned_resistor_evidence']=copy.deepcopy(update['evidence'])
            if 'wire_bbox' in item:item['wire_bbox']=list(box)
    return {"detections": trial_detections, "pins": trial_pins, "pin_points": trial_points,
            "extraction": trial, "extraction_options": options, "report": review,'boxes':trial_boxes}
