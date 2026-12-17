"""Image-only repeated-arc coil proposals; these do not authorize graph edits."""
import cv2
import numpy as np
from scipy.signal import find_peaks
from collections import Counter, defaultdict
import re
import copy

from .power import _red_mask
from .raw_junction_disks import attached_junction_centre


def coil_contact_models(rgb, *, nearest_terminal_contact=False, complete_arc_profile=False,
                        axial_terminal_contact=False, junction_neck_contacts=False):
    if type(junction_neck_contacts) is not bool or junction_neck_contacts and not (axial_terminal_contact and complete_arc_profile):
        raise ValueError('Junction neck contacts require complete axial coil mode')
    if not isinstance(axial_terminal_contact, bool) or axial_terminal_contact and not nearest_terminal_contact:
        raise ValueError('Axial coil contact requires explicit nearest terminal mode')
    if not isinstance(nearest_terminal_contact, bool):
        raise ValueError('Nearest coil terminal mode must be boolean')
    if not isinstance(complete_arc_profile, bool):
        raise ValueError('Complete arc profile mode must be boolean')
    p = rgb.astype(np.int16)
    red = _red_mask(rgb).astype(np.uint8)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    ink = ((np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2] + 25) &
           (p.max(axis=2) - p.min(axis=2) > 25)).astype(np.uint8)
    _, conductive = cv2.connectedComponents(ink, connectivity=8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    radii = cv2.distanceTransform(red, cv2.DIST_L2, 5)
    models = []
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        x, y, width, height = map(int, (x, y, width, height))
        horizontal = width >= height
        length, thickness = (width, height) if horizontal else (height, width)
        if length < 18 or length < 3.5 * thickness:
            continue
        if x < 3 or y < 3 or x + width + 3 >= red.shape[1] or y + height + 3 >= red.shape[0]:
            continue
        component = labels[y:y + height, x:x + width] == label
        oriented = component if horizontal else component.T
        columns = [np.flatnonzero(oriented[:, i]) for i in range(length)]
        if any(not len(column) for column in columns):
            continue
        start, stop = int(length * .1), int(length * .9)
        profile = np.array([column[0] for column in columns], dtype=float)[start:stop]
        amplitude = float(np.quantile(profile, .9) - np.quantile(profile, .1))
        peaks, properties = find_peaks(-profile, prominence=max(2, amplitude * .5),
                                        distance=max(2, length // 12))
        complete_profile_used = False
        if len(peaks) < 3 and complete_arc_profile:
            # A short coil may lose both outside arcs when the middle 80%
            # becomes the prominence search domain. Inspect the observed full
            # component instead; contact and repeated-spacing checks still apply.
            full = np.array([column[0] for column in columns], dtype=float)
            full_amplitude = float(np.quantile(full, .9)-np.quantile(full, .1))
            candidates, candidate_properties = find_peaks(
                -full, prominence=max(2, full_amplitude*.5), distance=max(2,length//12))
            if len(candidates) >= 3:
                start,peaks,properties=0,candidates,candidate_properties
                complete_profile_used=True
        if len(peaks) < 3:
            continue
        gaps = np.diff(peaks)
        spacing = float(np.median(gaps))
        if np.max(np.abs(gaps - spacing)) > .35 * spacing:
            continue
        # Adjacency locates contacts; it never fills gaps in the conductive image.
        adjacent = cv2.dilate(np.pad(component.astype(np.uint8), 2), np.ones((5, 5), np.uint8)) > 0
        local_green = green[y - 2:y + height + 2, x - 2:x + width + 2] & adjacent
        contacts = []
        neck_evidence=[]
        for first in (True, False):
            if horizontal:
                offset = 0 if first else width
                yy, xx = np.where(local_green[:, offset:offset + 4])
                xx, yy = xx + x - 2 + offset, yy + y - 2
                along = xx
            else:
                offset = 0 if first else height
                yy, xx = np.where(local_green[offset:offset + 4, :])
                xx, yy = xx + x - 2, yy + y - 2 + offset
                along = yy
            if not len(along) and nearest_terminal_contact:
                endpoint = (x if first else x+width-1) if horizontal else (y if first else y+height-1)
                cross = float(np.median(columns[0 if first else -1]))
                seed = [endpoint, y+cross] if horizontal else [x+cross, endpoint]
                candidates = []
                for py in range(max(0, int(seed[1])-4), min(rgb.shape[0], int(seed[1])+5)):
                    for px in range(max(0, int(seed[0])-4), min(rgb.shape[1], int(seed[0])+5)):
                        distance = float(np.linalg.norm(np.array([px, py])-seed))
                        axis_delta = (px-seed[0]) if horizontal else (py-seed[1])
                        cross_delta = (py-seed[1]) if horizontal else (px-seed[0])
                        outward = -1 if first else 1
                        allowed = (0 <= axis_delta*outward <= 4 and abs(cross_delta) <= 1
                                   if axial_terminal_contact else distance <= 4)
                        if not green[py, px] or not allowed:
                            continue
                        steps = max(2, int(np.ceil(distance))+1)
                        path = [(round(xx), round(yy)) for xx, yy in zip(
                            np.linspace(seed[0], px, steps), np.linspace(seed[1], py, steps))]
                        if all(ink[yy, xx] for xx, yy in path):
                            candidates.append((px, py))
                if candidates:
                    xx, yy = np.array(candidates, dtype=int).T
                    along = xx if horizontal else yy
            if not len(along) and junction_neck_contacts:
                from .junction_neck_contacts import observe_junction_neck
                outward=([-1,0] if first else [1,0]) if horizontal else ([0,-1] if first else [0,1])
                proof=observe_junction_neck(rgb,seed,outward)['contact']
                if proof is not None:
                    xx=np.array([proof['point'][0]],dtype=int)
                    yy=np.array([proof['point'][1]],dtype=int)
                    along=xx if horizontal else yy
                    neck_evidence.append(proof)
            if not len(along):
                break
            edge = along.max() if first else along.min()
            selected = along == edge
            point = [float(np.median(xx[selected])), float(np.median(yy[selected]))]
            if nearest_terminal_contact:
                endpoint = (x if first else x+width-1) if horizontal else (y if first else y+height-1)
                cross = float(np.median(columns[0 if first else -1]))
                seed = [endpoint, y+cross] if horizontal else [x+cross, endpoint]
                distances = (xx-seed[0])**2+(yy-seed[1])**2
                nearest = np.isclose(distances, distances.min(), atol=1e-8, rtol=0)
                point = [float(np.mean(xx[nearest])), float(np.mean(yy[nearest]))]
            source_y, source_x = np.argwhere(component)[0]
            source_region = conductive[y + source_y, x + source_x]
            px, py = map(round, point)
            if not source_region or conductive[py, px] != source_region:
                break
            contacts.append(point)
        if len(contacts) != 2 or abs(contacts[0][1 if horizontal else 0] - contacts[1][1 if horizontal else 0]) > 2:
            continue
        green_contacts = [list(point) for point in contacts]
        junctions = [attached_junction_centre(red, green, point, radii=radii) for point in contacts]
        for i, junction in enumerate(junctions):
            if junction is not None:
                cx, cy = map(round, junction["point"])
                if labels[cy, cx] == label:
                    contacts[i] = list(junction["point"])
                else:
                    junctions[i] = None
        models.append({"bbox": [x, y, x + width, y + height],
                       "orientation": "h" if horizontal else "v", "contacts": contacts,
                       "green_contacts": green_contacts, "terminal_junctions": junctions,
                       "arc_peaks": (peaks + start).tolist(),
                       "arc_prominences": properties["prominences"].tolist()})
        if complete_profile_used:
            models[-1]['profile_scope']='complete_observed_component'
        if neck_evidence:models[-1]['junction_neck_evidence']=neck_evidence
    return models


def supplemental_coil_contact_models(rgb, *, complete_arc_profile=False, axial_terminal_contact=False,
                                    junction_neck_contacts=False):
    if type(junction_neck_contacts) is not bool or junction_neck_contacts and not axial_terminal_contact:
        raise ValueError('Junction neck contacts require axial coil mode')
    if not isinstance(axial_terminal_contact,bool) or axial_terminal_contact and not complete_arc_profile:
        raise ValueError('Axial coil contact requires complete arc profile')
    if not isinstance(complete_arc_profile,bool):
        raise ValueError('Complete arc profile mode must be boolean')
    original = coil_contact_models(rgb)
    known = {tuple(model['bbox']) for model in original}
    combined = original + [model for model in coil_contact_models(rgb, nearest_terminal_contact=True)
                           if tuple(model['bbox']) not in known]
    if complete_arc_profile:
        known={tuple(model['bbox']) for model in combined}
        combined += [model for model in coil_contact_models(
            rgb,nearest_terminal_contact=True,complete_arc_profile=True) if tuple(model['bbox']) not in known]
    if axial_terminal_contact:
        known={tuple(model['bbox']) for model in combined}
        combined += [model for model in coil_contact_models(
            rgb,nearest_terminal_contact=True,complete_arc_profile=True,axial_terminal_contact=True)
            if tuple(model['bbox']) not in known]
    if junction_neck_contacts:
        known={tuple(model['bbox']) for model in combined}
        combined += [model for model in coil_contact_models(rgb,nearest_terminal_contact=True,
            complete_arc_profile=True,axial_terminal_contact=True,junction_neck_contacts=True)
            if tuple(model['bbox']) not in known]
    return combined


def plan_owned_coil_contacts(rgb, detections, junctions, *, nearest_contact_fallback=False,
                             complete_arc_profile=False, axial_terminal_contact=False,
                             junction_neck_contacts=False, nominal_shape_alternatives=False):
    """Bind proposals to existing numbered pins, without changing any graph."""
    from .passive_recovery import _gap
    from .topology import project
    from .wire_refinement import contact_colour_supported

    report = {"updates": [], "rejected": [], "preserved": []}
    if type(nominal_shape_alternatives) is not bool:
        raise ValueError('Nominal coil alternatives require boolean opt-in')
    if junctions is None:
        report["rejected"].append({"reason": "missing_junction_snapshot"})
        return report
    if not isinstance(nearest_contact_fallback, bool):
        raise ValueError('Coil nearest contact fallback must be boolean')
    if not isinstance(complete_arc_profile,bool) or complete_arc_profile and not nearest_contact_fallback:
        raise ValueError('Complete arc profile requires explicit nearest-contact fallback')
    if not isinstance(axial_terminal_contact,bool) or axial_terminal_contact and not (complete_arc_profile and nearest_contact_fallback):
        raise ValueError('Axial coil contact requires complete profile and nearest fallback')
    models = (supplemental_coil_contact_models(rgb,complete_arc_profile=complete_arc_profile,
                                             axial_terminal_contact=axial_terminal_contact,
                                             junction_neck_contacts=junction_neck_contacts)
              if nearest_contact_fallback else coil_contact_models(rgb))
    counts = Counter(d["designator"] for d in detections)
    candidates, claims = {}, defaultdict(list)
    red = _red_mask(rgb)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    alternatives=set()
    for index, item in enumerate(detections):
        if item["type"] != "l" or not item.get("text_anchor"):
            continue
        anchor = item["text_anchor"]
        if anchor["text"].strip() != item["designator"] or not re.fullmatch(r"L\d+", item["designator"]):
            continue
        choices = [i for i, model in enumerate(models) if _gap(model["bbox"], anchor["bbox"]) <= max(
            3 * min(model["bbox"][2] - model["bbox"][0], model["bbox"][3] - model["bbox"][1]),
            2 * (anchor["bbox"][3] - anchor["bbox"][1]))]
        if nominal_shape_alternatives:
            from .owned_coil_alternatives import owned_nominal_coil_alternative
            alternative=owned_nominal_coil_alternative(item,models,red,green)
            if alternative is not None:
                choices=[next(i for i,m in enumerate(models) if m is alternative)]
                alternatives.add(index)
        candidates[index] = choices
        for i in choices:
            claims[i].append(index)
    barriers = [j["point"] if isinstance(j["point"], (list, tuple)) else
                [j["point"]["x"], j["point"]["y"]] for j in junctions if j.get("connected") is False]
    known = [(d["designator"], pin["point"]) for d in detections for pin in d.get("pins", [])]
    for index, choices in candidates.items():
        item = detections[index]
        cid = item["designator"]
        if (counts[cid] != 1 or item["text_anchor"].get("score", 0) < .9 or
                len(choices) != 1 or len(claims[choices[0]]) != 1):
            report["rejected"].append({"component": cid, "reason": "nonexclusive_anchor_or_model"})
            continue
        model = models[choices[0]]
        a, b, c, d = model["bbox"]
        if any(other["designator"] != cid and min(c, other["bbox"][2]) > max(a, other["bbox"][0])
               and min(d, other["bbox"][3]) > max(b, other["bbox"][1]) for other in detections):
            report["rejected"].append({"component": cid, "reason": "body_has_other_owner"})
            continue
        old = item.get("pins", [])
        alternative=index in alternatives
        axis = 0 if model["orientation"] == "h" else 1
        middle = sum(point[axis] for point in model["contacts"]) / 2
        if (len(old) != 2 or len({str(pin["number"]) for pin in old}) != 2 or
                not alternative and item.get("orientation") != model["orientation"]):
            report["rejected"].append({"component": cid, "reason": "unknown_pin_identity_or_axis"})
            continue
        ordered = sorted(old, key=lambda pin: pin["point"][axis])
        if alternative:
            # Reuse the existing symmetric-passive convention only for pins
            # proven to be unchanged defaults, never for measured pin numbers.
            first='1' if axis==0 else '2'
            ordered=sorted(old,key=lambda pin:str(pin['number'])!=first)
        if not alternative and not ordered[0]["point"][axis] < middle < ordered[1]["point"][axis]:
            report["rejected"].append({"component": cid, "reason": "ambiguous_existing_pin_sides"})
            continue
        leads = []
        for point, side in zip(model["contacts"], (a if axis == 0 else b, c - 1 if axis == 0 else d - 1)):
            end = list(point)
            end[axis] = side
            leads.append([point, end])
        if any(project(q, line)[0] <= 2 for q in barriers for line in leads):
            report["rejected"].append({"component": cid, "reason": "explicit_disconnection"})
            continue
        if any(owner != cid and project(point, line)[0] <= 2 for owner, point in known for line in leads):
            report["rejected"].append({"component": cid, "reason": "lead_has_other_pin"})
            continue
        centre = [(a + c) / 2, (b + d) / 2]
        points, preserved = {}, []
        for pin, contact in zip(ordered, model["contacts"]):
            x, y = pin["point"]
            outward = [2 * x - centre[0], 2 * y - centre[1]]
            supported = contact_colour_supported(red, green, {"x": x, "y": rgb.shape[0] - y},
                {"x": outward[0], "y": rgb.shape[0] - outward[1]}, rgb.shape[0])
            number = str(pin["number"])
            points[number] = list(pin["point"] if supported else contact)
            if supported:
                preserved.append(number)
        if len(preserved) == 2 or all(points[str(pin["number"])] == list(pin["point"]) for pin in old):
            report["preserved"].append(cid)
            continue
        report["updates"].append({"component": cid, "points": points, "evidence": model,
                                  "preserved_pin_numbers": preserved, "lead_segments": leads})
        if alternative:
            report['updates'][-1].update(geometry_source='nominal_coil_shape_alternative',
                body_bbox=list(model['bbox']),pin_numbering_source='existing_symmetric_passive_axis_convention')
    return report


def rebuild_coil_contacts(rgb, texts, detections, components, pins, pin_points, boxes,
                          baseline, wire_settings, extraction_options, topology_settings, *,
                          nearest_contact_fallback=False, complete_arc_profile=False,
                          axial_terminal_contact=False, junction_neck_contacts=False,
                          nominal_shape_alternatives=False):
    """Re-extract after owned pin proposals, rolling back unrelated partition edits."""
    from .topology import build_graph, project
    from .triangle_contacts import _partition_preserved
    from .wire import extract_segments

    review = plan_owned_coil_contacts(rgb, detections, baseline["junctions"],
                                     nearest_contact_fallback=nearest_contact_fallback,
                                     complete_arc_profile=complete_arc_profile,
                                     axial_terminal_contact=axial_terminal_contact,
                                     junction_neck_contacts=junction_neck_contacts,
                                     nominal_shape_alternatives=nominal_shape_alternatives)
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
        raise ValueError("Coil source pin count changed")
    for i, (item, pin) in enumerate(flat):
        cid, number = item["designator"], str(pin["number"])
        if cid not in updates:
            continue
        point = updates[cid]["points"][number]
        if list(pin["point"]) != point:
            movable.add(cid + "." + number)
        pin["point"] = list(point)
        trial_points[i] = tuple(point)
        trial_pins[cid]["pin_" + number]["point"] = {"x": point[0], "y": point[1]}
    # Replace only the uniquely owned provisional mask; retain the legacy coil
    # body-clear policy and protect all unrelated masks.
    trial_boxes=copy.deepcopy(boxes)
    for item in detections:
        update=updates.get(item['designator'],{})
        if update.get('geometry_source')!='nominal_coil_shape_alternative':continue
        old=item.get('wire_bbox',item['bbox'])
        matches=[i for i,b in enumerate(trial_boxes) if list(b)==list(old)]
        if len(matches)!=1:
            review['rejected'].append(dict(component=item['designator'],reason='nonunique_source_body_box'))
            return unchanged
        trial_boxes[matches[0]]=list(update['body_bbox'])
    trial = extract_segments(rgb, texts, trial_boxes, trial_points, wire_settings, **extraction_options)
    barriers = [j["point"] for j in trial["junctions"] if j.get("connected") is False]
    if any(project(q, line)[0] <= 2 for q in barriers
           for update in updates.values() for line in update["lead_segments"]):
        review["rejected"].append({"reason": "post_extraction_disconnection"})
        return unchanged

    def graph(extraction, observed):
        lines = lambda key: [[[float(x), float(y)] for x, y in segment]
                              for segment in extraction[key]]
        return build_graph({"coordinate_system": "image_top_left",
            "image_size": [rgb.shape[1], rgb.shape[0]], "components": components, "pins": observed,
            "wires": lines("segments"), "connectors": lines("connectors"),
            "junctions": extraction["junctions"], "logical_groups": []}, **topology_settings)[0]

    if not _partition_preserved(graph(baseline, pins), graph(trial, trial_pins), movable):
        review["rejected"].append({"reason": "protected_pin_partition_changed"})
        return unchanged
    review["committed"] = list(updates)
    for item in trial_detections:
        update=updates.get(item['designator'],{})
        if update.get('geometry_source')!='nominal_coil_shape_alternative':continue
        box=list(update['body_bbox']);item.update(bbox=box,output_bbox=list(box),
            centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],orientation=update['evidence']['orientation'],
            visible_passive_pins=True,measured_coil_geometry=copy.deepcopy(update['evidence']))
        if 'wire_bbox' in item:item['wire_bbox']=list(box)
    return {"detections": trial_detections, "pins": trial_pins, "pin_points": trial_points,
            "extraction": trial, "report": review,'boxes':trial_boxes}
