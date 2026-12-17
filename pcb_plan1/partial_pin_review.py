"""Image-only supplemental pins without rewriting baseline wire topology."""
import copy
import math
from collections import defaultdict

import numpy as np

from .ic_ocr_review import supplement
from .oriented_pin_review import rotate_box, restore_box
from .power import _red_mask
from .visible_ic_pins import _horizontal_leads, explicit_numbered_pins


def lead_slots(item, red, *, require_complete=False):
    slots = []
    a, b, c, d = item["bbox"]
    for vertical in (False, True):
        box = [b, a, d, c] if vertical else [a, b, c, d]
        for side in ("left", "right"):
            for x, y in _horizontal_leads(red.T if vertical else red, box, side,
                                           require_complete=require_complete):
                slots.append({"point": [y, x] if vertical else [x, y],
                              "side": ("top" if side == "left" else "bottom") if vertical else side})
    return slots


def pin_side(point, box):
    x, y = point
    a, b, c, d = box
    return ("left" if x < a and b <= y <= d else
            "right" if x > c and b <= y <= d else
            "top" if y < b and a <= x <= c else
            "bottom" if y > d and a <= x <= c else None)


def same_slot(first, second, box, tolerance=8):
    side = pin_side(first, box)
    if side is None or pin_side(second, box) != side:
        return False
    axis = 1 if side in {"left", "right"} else 0
    return abs(first[axis] - second[axis]) <= tolerance


def ground_contact(pin, item, detections, red):
    """Use an already detected, physically touching ground's own contact, not its bar."""
    point = pin["point"]
    side = pin_side(point, item["bbox"])
    if side is None:
        return pin
    axis = 0 if side in {"left", "right"} else 1
    across = 1 - axis
    edge = item["bbox"][(0 if side == "left" else 2) if axis == 0 else (1 if side == "top" else 3)]
    matches = []
    overlaps_ground = False
    for other in detections:
        if other.get("type") != "gnd":
            continue
        a, b, c, d = other.get("output_bbox", other["bbox"])
        if not a - 3 <= point[0] <= c + 3 or not b - 3 <= point[1] <= d + 3:
            continue
        overlaps_ground = True
        tip = other.get("power_tip")
        if tip is None or not all(math.isfinite(v) for v in tip):
            continue
        if abs(tip[across] - point[across]) > 3 or math.dist(tip, point) > 35:
            continue
        if not min(edge, point[axis]) < tip[axis] < max(edge, point[axis]):
            continue
        samples = max(8, math.ceil(abs(tip[axis] - edge)))
        contacts = []
        for t in np.linspace(0, 1, samples):
            location = list(tip)
            location[axis] = edge + t * (tip[axis] - edge)
            x, y = map(round, location)
            if not 1 <= x < red.shape[1] - 1 or not 1 <= y < red.shape[0] - 1:
                contacts.append(False)
            else:
                contacts.append(bool(red[y - 1:y + 2, x - 1:x + 2].any()))
        if sum(contacts) >= .9 * len(contacts):
            matches.append(tip)
    if not overlaps_ground:
        return pin
    if len(matches) != 1:
        return None
    return {**pin, "point": list(matches[0])}


def merge_confirmed(item, views, detections, red):
    original = item["pins"]
    existing = {pin["number"]: pin for pin in original}
    if len(existing) != len(original):
        return [], "duplicate_existing_numbers"
    credible, anchor_seen = [], False
    for pins in views:
        if any(pin["number"] in existing and
               (existing[pin["number"]]["name"] != pin["name"] or
                math.dist(existing[pin["number"]]["point"], pin["point"]) > 12) for pin in pins):
            continue
        anchor_seen |= any(pin["number"] in existing for pin in pins)
        credible.extend(pin for pin in pins if pin["number"] not in existing)
    if not anchor_seen:
        return [], "no_existing_anchor"
    choices = defaultdict(list)
    for pin in credible:
        choices[pin["number"]].append(pin)
    proposals = []
    for number, group in choices.items():
        first = group[0]
        if any(p["name"] != first["name"] or math.dist(p["point"], first["point"]) > 2 for p in group):
            continue
        if number.isdigit() and sum(any(c.isalpha() for c in p["number"]) for p in original) > len(original) / 2:
            continue
        proposals.append(first)
    # Rotations can turn a 6 into a 9: competing numbers at one lead both abstain.
    proposals = [pin for pin in proposals if not any(other is not pin and
                  same_slot(pin["point"], other["point"], item["bbox"], tolerance=2)
                  for other in proposals)]
    result = []
    for pin in proposals:
        if any(same_slot(pin["point"], p["point"], item["bbox"]) for p in original):
            continue
        adjusted = ground_contact(pin, item, detections, red)
        if adjusted is not None:
            result.append(copy.deepcopy(adjusted))
    return result, None


def recover_partial_pins(detections, rgb, ocr, max_boxes=4):
    report = {"boxes_examined": 0, "pins_added": 0, "additions": [], "warnings": []}
    callback = getattr(ocr, "read_box_black_detect_views", None)
    if not callable(callback):
        return report
    red = _red_mask(rgb)
    pixels = np.asarray(rgb).astype(np.int16)
    ink = ((pixels.max(axis=2) < 190) & (pixels[:, :, 1] > pixels[:, :, 0] + 25) &
           (pixels[:, :, 2] > pixels[:, :, 0] + 25))
    height, width = rgb.shape[:2]
    eligible = []
    for item in detections:
        pins = item.get("pins", [])
        if item.get("type") != "box" or not 1 <= len(pins) <= 32:
            continue
        a, b, c, d = item["bbox"]
        if not all(math.isfinite(v) for v in (a, b, c, d)) or not 0 < max(c - a, d - b) <= 400:
            continue
        slots = lead_slots(item, red)
        uncovered = sum(not any(same_slot(slot["point"], p["point"], item["bbox"]) for p in pins)
                        for slot in slots)
        if uncovered:
            eligible.append((-uncovered, item))
    eligible.sort(key=lambda row: row[0])
    for _, item in eligible[:max_boxes]:
        report["boxes_examined"] += 1
        try:
            views = []
            for turn in (0, 1, 3):
                rotated = np.ascontiguousarray(np.rot90(rgb, turn))
                texts = callback(rotated, rotate_box(item["bbox"], width, height, turn))
                parsed = []
                for key in ("first", "second"):
                    restored = [{**t, "bbox": restore_box(t["bbox"], width, height, turn)} for t in texts[key]]
                    parsed.append(explicit_numbered_pins(item, restored, red, label_ink=ink, numeric_names=True))
                views.append(supplement([], *parsed, require_number_style=False))
            additions, rejection = merge_confirmed(item, views, detections, red)
            if additions:
                item["pins"].extend(additions)
                report["pins_added"] += len(additions)
                report["additions"].append({"designator": item.get("designator"), "pins": additions})
            if rejection:
                report["warnings"].append({"type": "partial_pin_review_abstained",
                                           "designator": item.get("designator"), "reason": rejection})
        except Exception as error:
            report["warnings"].append({"type": "partial_pin_review_failed", "designator": item.get("designator"),
                                       "error_type": type(error).__name__})
    return report


def append_unique_members(output, extended, added_refs):
    """Append only uniquely anchored new refs; never move old refs or wire edges."""
    from .edarace_bridge import parse_hypergraph

    owners = defaultdict(set)
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net["hyperGraph"], output["components"]):
            owners[ref].add(nid)
    proposals = defaultdict(set)
    for net in extended["nets"].values():
        members = set(parse_hypergraph(net["hyperGraph"], output["components"]))
        anchors = set().union(*(owners[ref] for ref in members - added_refs))
        if len(anchors) == 1:
            for ref in members & added_refs:
                proposals[ref].update(anchors)
    attached = {}
    for ref in sorted(added_refs):
        if len(proposals[ref]) != 1:
            attached[ref] = "unattached"
            continue
        nid = next(iter(proposals[ref]))
        members = parse_hypergraph(output["nets"][nid]["hyperGraph"], output["components"])
        output["nets"][nid]["hyperGraph"] = "(" + ",".join(members + [ref]) + ")"
        attached[ref] = "attached"
    return attached


def review_partial_output(output, perception, detections, rgb, ocr, config, y_origin,
                          recovery=None, use_output_boxes=False):
    from .pin_refinement import (refine_output_pin_tips, refine_output_junction_centres,
                                 refine_output_no_connect_centres, refine_output_colour_transitions)
    from .topology import build_graph

    candidates = copy.deepcopy(detections)
    for item in candidates:
        if use_output_boxes and item.get('designator') in output['components']:
            box = output['components'][item['designator']]['bbox']
            item['bbox'] = [box[0], y_origin-box[3], box[2], y_origin-box[1]]
        group = output["pins"].get(item.get("designator"), {})
        item["pins"] = [{"number": key.removeprefix("pin_"), "name": pin["pinname"],
                         "point": [pin["point"]["x"], y_origin - pin["point"]["y"]]}
                        for key, pin in group.items()]
    report = (recovery or recover_partial_pins)(candidates, rgb, ocr)
    report["pin_attachments"] = {}
    if not report["pins_added"]:
        return report
    refined = copy.deepcopy(output)
    added = set()
    for entry in report["additions"]:
        cid = entry["designator"]
        for pin in entry["pins"]:
            key = "pin_" + pin["number"]
            refined["pins"].setdefault(cid, {})[key] = {
                "pinname": pin["name"],
                "point": {"x": pin["point"][0], "y": y_origin - pin["point"][1]}}
            added.add((cid, key))
    refine_output_pin_tips(refined, rgb, y_origin)
    settings = config.get("pin_refinement", {}) or {}
    if settings.get("junction_centres", False):
        refine_output_junction_centres(refined, rgb, y_origin,
                                      extended_search=settings.get("extended_junction_search", False))
    if settings.get("no_connect_centres", False):
        refine_output_no_connect_centres(refined, rgb, y_origin)
    if settings.get("colour_transitions", False):
        refine_output_colour_transitions(refined, rgb, y_origin)
    # Refine on a copy, committing only additions so old points remain identical.
    augmented = copy.deepcopy(perception)
    augmented["pins"] = copy.deepcopy(output["pins"])
    for cid, key in added:
        augmented["pins"].setdefault(cid, {})[key] = copy.deepcopy(refined["pins"][cid][key])
    for group in augmented["pins"].values():
        for pin in group.values():
            pin["point"]["y"] = y_origin - pin["point"]["y"]
    extended, _ = build_graph(augmented, **(config.get("topology", {}) or {}))
    new_refs = {cid + "." + key.removeprefix("pin_") for cid, key in added}
    report["pin_attachments"] = append_unique_members(output, extended, new_refs)
    if recovery is not None and (config.get('pin_recovery', {}) or {}).get('new_physical_pin_nets', False):
        from .new_pin_physical_regions import propose_new_regions
        novel = propose_new_regions(output, extended, new_refs, rgb, y_origin)
        branches = dict(plans={})
        if (config.get('pin_recovery', {}) or {}).get('new_pin_testpoint_branches', False):
            from .new_pin_testpoint_branches import plan_testpoint_branches
            branches = plan_testpoint_branches(output, novel['proposals'], rgb, y_origin)
            novel['testpoint_branches'] = branches
        for proposal in novel['proposals']:
            ref = proposal['ref']
            if report['pin_attachments'].get(ref) != 'unattached':
                continue
            if ref in branches['plans']:
                branch = branches['plans'][ref]
                nid = branch['target_net']
                net = output['nets'][nid]
                net['hyperGraph'] = '('+branch['target_ref']+','+ref+')'
                net['edges'] = {'edge_'+str(i+1): edge for i, edge in enumerate(branch['edges'])}
                proposal['committed_net'] = nid
                report['pin_attachments'][ref] = 'attached_observed_testpoint_branch'
                continue
            index = len(output['nets'])+1
            while f'NET_{index:04d}' in output['nets']:
                index += 1
            nid = f'NET_{index:04d}'
            output['nets'][nid] = dict(hyperGraph='('+ref+')', edges={'edge_1': proposal['edge']})
            proposal['committed_net'] = nid
            report['pin_attachments'][ref] = 'attached_new_physical_net'
        novel['prediction_mutated'] = any('committed_net' in p for p in novel['proposals'])
        report['new_physical_regions'] = novel
    for cid, key in added:
        output["pins"].setdefault(cid, {})[key] = copy.deepcopy(refined["pins"][cid][key])
    for ref, state in report["pin_attachments"].items():
        if state == "unattached":
            report["warnings"].append({"type": "partial_pin_connection_abstained", "pin": ref})
    return report
