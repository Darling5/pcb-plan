"""Correct isolated repeated-name pin IDs using explicitly confirmed image labels."""
import copy
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph, split_ref


def no_connect_cross(rgb, point, search_radius=7, reject_ambiguous=False):
    px, py = (round(value) for value in point)
    if not (0 <= px < rgb.shape[1] and 0 <= py < rgb.shape[0]):
        return None
    left, top = max(0, px - search_radius - 17), max(0, py - 20)
    pixels = np.asarray(rgb)[top:min(rgb.shape[0], py + 21),
                             left:min(rgb.shape[1], px + search_radius + 18)].astype(np.int16)
    if not pixels.size:
        return None
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 15) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 15) & (pixels[:, :, 1] < 245))

    def hit(x, y):
        if not (1 <= x < green.shape[1] - 1 and 1 <= y < green.shape[0] - 1):
            return False
        return bool(green[y - 1:y + 2, x - 1:x + 2].any())

    candidates = []
    for cy in range(py - top - 3, py - top + 4):
        for cx in range(px - left - search_radius, px - left + search_radius + 1):
            if not hit(cx, cy):
                continue
            diagonal = sum(hit(cx + dx * r, cy + dy * r)
                           for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)) for r in range(4, 9))
            axial = sum(hit(cx + dx * r, cy + dy * r)
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) for r in range(4, 9))
            continued_wire = any(hit(cx + dx * r, cy + dy * r)
                                 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                                                (1, 1), (1, -1), (-1, 1), (-1, -1)) for r in (12, 15))
            if diagonal >= 18 and axial <= 4 and not continued_wire:
                centre = (cx + left, cy + top)
                candidates.append((-diagonal, axial, math.dist(centre, point), centre))
    if not candidates:
        return None
    best = min(candidates)[-1]
    if reject_ambiguous and any(math.dist(best, candidate[-1]) > 4 for candidate in candidates):
        return None
    return best


def add_explicit_no_connect_pins(output, cid, confirmed, names, rgb, y_origin):
    result = copy.deepcopy(output)
    group = result["pins"].setdefault(cid, {})
    votes = Counter(pin["number"] for pin in confirmed)
    proposals = []
    for evidence in confirmed:
        number, name = evidence["number"], evidence["name"]
        if votes[number] != 1 or "pin_" + number in group or names.get(number) != name:
            continue
        centre = no_connect_cross(rgb, evidence["point"])
        if centre is None:
            continue
        existing = [(pin["point"]["x"], y_origin - pin["point"]["y"]) for pin in group.values()]
        if any(math.dist(centre, point) <= 5 for point in existing):
            continue
        proposals.append({"number": number, "name": name, "point": list(centre)})
    added = [proposal for proposal in proposals if not any(
        other is not proposal and math.dist(proposal["point"], other["point"]) <= 5
        for other in proposals)]
    for proposal in added:
        x, y = proposal["point"]
        group["pin_" + proposal["number"]] = {"pinname": proposal["name"],
                                               "point": {"x": float(x), "y": float(y_origin - y)}}
    return result, added


def prune_no_connect_singletons(output, rgb, y_origin):
    result = copy.deepcopy(output)
    refs_by_net = {nid: parse_hypergraph(net.get("hyperGraph"), output["components"])
                   for nid, net in output["nets"].items()}
    membership = Counter(ref for refs in refs_by_net.values() for ref in refs)
    removed = []
    for nid, net in output["nets"].items():
        refs = refs_by_net[nid]
        if len(refs) != 1 or net.get("edges") != {} or membership[refs[0]] != 1:
            continue
        resolved = split_ref(refs[0], output["components"])
        if resolved is None:
            continue
        cid, number = resolved
        pin = output["pins"].get(cid, {}).get("pin_" + number)
        if pin is None:
            continue
        try:
            point = [float(pin["point"]["x"]), y_origin - float(pin["point"]["y"])]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in point):
            continue
        centre = no_connect_cross(rgb, point)
        if centre is not None:
            del result["nets"][nid]
            removed.append({"net": nid, "pin": refs[0], "cross": list(centre)})
    return result, {"nets_removed": len(removed), "removed": removed}


def correct_isolated_pin_numbers(output, cid, confirmed, names, y_origin, tolerance=2.0):
    result = copy.deepcopy(output)
    group = output["pins"].get(cid, {})
    name_counts = Counter(names.values())
    votes = Counter(pin["number"] for pin in confirmed)
    proposals = []
    for evidence in confirmed:
        target, name = evidence["number"], evidence["name"]
        if (votes[target] != 1 or "pin_" + target in group or names.get(target) != name or
                name_counts[name] < 2):
            continue
        candidates = []
        for key, pin in group.items():
            number = key.removeprefix("pin_")
            point = (pin["point"]["x"], y_origin - pin["point"]["y"])
            if (pin["pinname"] == name and names.get(number) == name and
                    math.dist(point, evidence["point"]) <= tolerance):
                candidates.append(key)
        if len(candidates) != 1:
            continue
        old = candidates[0].removeprefix("pin_")
        isolated = True
        for net in output["nets"].values():
            refs = parse_hypergraph(net["hyperGraph"], output["components"])
            if any(split_ref(ref, output["components"]) == (cid, old) for ref in refs):
                if len(refs) != 1 or net["edges"]:
                    isolated = False
        if isolated:
            proposals.append({"old": old, "number": target, "name": name})
    old_counts = Counter(item["old"] for item in proposals)
    proposals = [item for item in proposals if old_counts[item["old"]] == 1]
    for item in proposals:
        old, target = item["old"], item["number"]
        result["pins"][cid]["pin_" + target] = result["pins"][cid].pop("pin_" + old)
        for net in result["nets"].values():
            refs = parse_hypergraph(net["hyperGraph"], output["components"])
            changed = [f"{cid}.{target}" if split_ref(ref, output["components"]) == (cid, old)
                       else ref for ref in refs]
            if refs != changed:
                net["hyperGraph"] = "(" + ",".join(changed) + ")"
    return result, proposals


def review_isolated_output_pins(output, rgb, y_origin, read_views, library, max_boxes=2, add_only=False):
    from .ic_ocr_review import supplement
    from .power import _red_mask
    from .visible_ic_pins import explicit_numbered_pins

    report = {"boxes_examined": 0, "numbers_corrected": 0, "corrections": [], "warnings": []}
    if add_only:
        report.update({"pins_added": 0, "additions": []})
    eligible = []
    for cid, component in output["components"].items():
        if component["type"] != "box":
            continue
        part = str(component.get("name") or component.get("Name") or "").upper()
        names = library.get(part, {})
        counts = Counter(names.values())
        group = output["pins"].get(cid, {})
        missing = any("pin_" + number not in group for number in names)
        repeated_missing = any(counts[pin["pinname"]] > 1 and any(
            name == pin["pinname"] and "pin_" + number not in group
            for number, name in names.items()) for pin in group.values())
        if not (missing if add_only else repeated_missing):
            continue
        eligible.append((cid, component, names))
    if not eligible:
        return report
    red = _red_mask(rgb)
    pixels = np.asarray(rgb).astype(np.int16)
    label_ink = ((pixels.max(axis=2) < 190) &
                 (pixels[:, :, 1] > pixels[:, :, 0] + 25) &
                 (pixels[:, :, 2] > pixels[:, :, 0] + 25))
    for cid, component, names in eligible[:max_boxes]:
        report["boxes_examined"] += 1
        x1, y1, x2, y2 = component["bbox"]
        box = {"bbox": [x1, y_origin - y2, x2, y_origin - y1]}
        try:
            views = read_views(rgb, box["bbox"])
            first = explicit_numbered_pins(box, views["first"], red, label_ink=label_ink)
            second = explicit_numbered_pins(box, views["second"], red, label_ink=label_ink)
            confirmed = supplement([], first, second, require_number_style=False)
            changes, additions = [], []
            if add_only:
                corrected, additions = add_explicit_no_connect_pins(output, cid, confirmed, names, rgb, y_origin)
            else:
                corrected, changes = correct_isolated_pin_numbers(output, cid, confirmed, names, y_origin)
            if changes or additions:
                output.clear()
                output.update(corrected)
            if changes:
                report["numbers_corrected"] += len(changes)
                report["corrections"].append({"designator": cid, "changes": changes})
            if additions:
                report["pins_added"] += len(additions)
                report["additions"].append({"designator": cid, "pins": additions})
        except Exception as error:
            report["warnings"].append({"type": "isolated_pin_review_failed", "designator": cid,
                                       "detail": str(error)})
    return report
