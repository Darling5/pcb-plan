"""Revalidate isolated existing IC incidence without changing terminal geometry."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .local_contact_evidence import record_contact_evidence
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected


def observed_terminal_targets(output, points, source_ref, base_targets):
    targets = copy.deepcopy(base_targets)
    for nid, net in output["nets"].items():
        if nid in base_targets:
            continue
        for ref in parse_hypergraph(net["hyperGraph"], output["components"]):
            if ref == source_ref or ref not in points:
                continue
            resolved = split_ref(ref, output["components"])
            if resolved is None:
                continue
            cid, number = resolved
            pin = output.get("pins", {}).get(cid, {}).get("pin_" + number, {})
            name = str(pin.get("pinname", "")).upper().replace(" ", "")
            if not name or name in {"NC", "N/C", "DNC", "NO_CONNECT"}:
                continue
            point = list(points[ref])
            targets.setdefault(nid, []).append([point, list(point)])
    return targets


def _terminal_request(output, rgb, ref, source, point, targets, context, boxes, barriers,
                      members, points, green, connected):
    catalog = observed_terminal_targets(output, points, ref, targets)
    context = {**context, "purpose": "observed_terminal_pair_candidate",
               "target_members": {nid: members[nid] for nid in catalog}}
    record = record_contact_evidence(rgb, point, catalog, context=context,
                                     blocked_boxes=list(boxes.values()), disconnect_points=barriers)
    evidence = record["evidence"]
    target = (evidence.get("contact_path_target") or {}).get("target")
    if not evidence.get("bounded_first_contact") or target is None:
        return None, evidence.get("frontier_state", evidence["state"])
    if len(members[target]) != 1 or output["nets"][target].get("edges") != {}:
        return None, "target_not_empty_singleton"
    other = members[target][0]
    path = evidence.get("contact_path_image", [])
    if (not path or math.dist(point, path[0]) > math.sqrt(.5) + 1e-7 or
            math.dist(points[other], path[-1]) > math.sqrt(.5) + 1e-7):
        return None, "terminal_path_endpoint_mismatch"
    if any(key not in {ref, other} and any(math.dist(p, q) <= 2 for q in path)
           for key, p in points.items()):
        return None, "terminal_path_has_third_pin"
    # Non-green pixels require endpoint proximity or an explicit connected dot.
    if (sum(bool(green[y, x]) for x, y in path) < 3 or
            any(not green[y, x] and min(math.dist(q, point), math.dist(q, points[other])) > 2
                and not any(math.dist(q, node) <= 2 for node in connected)
                for q in path for x, y in [q])):
        return None, "terminal_path_not_green_wire"
    return {"pin": ref, "target_pin": other, "source_net": source,
            "target_net": target, "contact_record": record}, None


def revalidate_pin_incidence(output, rgb, y_origin, *, junctions=None, include_terminal_targets=False):
    """Require a full visible lead, unique slot, and bounded raw first contact.

    No new pin identity, coordinate update, emitted wire or global snap change.
    Absent disconnection evidence is not equivalent to an empty marker list.
    """
    result = copy.deepcopy(output)
    if junctions is None:
        return result, {"joins": [], "skipped": {"missing_junction_snapshot": 1}}
    components = output["components"]
    members = {nid: parse_hypergraph(net.get("hyperGraph"), components)
               for nid, net in output["nets"].items()}
    owners = defaultdict(set)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].add(nid)
    points = {cid + "." + key.removeprefix("pin_"):
              (pin["point"]["x"], y_origin - pin["point"]["y"])
              for cid, group in output["pins"].items() for key, pin in group.items()}
    boxes = {cid: [c["bbox"][0], y_origin - c["bbox"][3],
                   c["bbox"][2], y_origin - c["bbox"][1]] for cid, c in components.items()}
    targets = {nid: [[(p["x"], y_origin - p["y"]) for p in edge] for edge in net["edges"].values()]
               for nid, net in output["nets"].items() if net.get("edges") and members[nid]}
    barriers = [j["point"] if isinstance(j["point"], list) else
                (j["point"]["x"], j["point"]["y"])
                for j in junctions if j.get("connected") is False]
    red = _red_mask(rgb)
    pixels = rgb.astype("int16")
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25)).astype("uint8")
    terminal_barriers = list(barriers)
    connected = [j["point"] for j in junctions if j.get("connected") is True]
    if include_terminal_targets:
        from .wire import _runs, junction_dots
        short_crossings = junction_dots(green, _runs(green, True, 7, 5), _runs(green, False, 7, 5))
        terminal_barriers.extend(j["point"] for j in short_crossings if j["connected"] is False
            and not any(math.dist(j["point"], node) <= 2 for node in connected))
    coloured = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25) &
                (pixels.max(axis=2) - pixels.min(axis=2) > 25))
    slots = {cid: lead_slots({"bbox": boxes[cid]}, red) for cid, c in components.items()
             if c["type"] == "box"}
    complete_slots = {cid: lead_slots({"bbox": boxes[cid]}, red, require_complete=True) for cid in slots}
    claims = defaultdict(list)
    matches = {}
    for ref, point in points.items():
        cid, _ = split_ref(ref, components)
        choices = [i for i, slot in enumerate(slots.get(cid, [])) if math.dist(slot["point"], point) <= 3]
        matches[ref] = choices
        for index in choices:
            claims[cid, index].append(ref)
    proposals, skipped = [], Counter()
    terminal_requests, terminal_rejected = {}, []
    for source, refs in members.items():
        if len(refs) != 1 or output["nets"][source].get("edges") != {}:
            continue
        ref = refs[0]
        resolved = split_ref(ref, components)
        if resolved is None or ref not in points or len(owners[ref]) != 1:
            continue
        cid, number = resolved
        if components[cid]["type"] != "box":
            continue
        pin = output["pins"][cid]["pin_" + number]
        name = str(pin.get("pinname", "")).upper().replace(" ", "")
        if not name or name in {"NC", "N/C", "DNC", "NO_CONNECT"}:
            skipped["no_connect_or_unlabelled"] += 1
            continue
        choices = matches[ref]
        if len(choices) != 1 or len(claims[cid, choices[0]]) != 1:
            skipped["not_unique_visible_terminal"] += 1
            continue
        if slots[cid][choices[0]] not in complete_slots[cid]:
            skipped["scan_clipped_visible_lead"] += 1
            continue
        point = points[ref]
        face = body_end(point, boxes[cid])
        if face is None:
            skipped["no_body_face"] += 1
            continue
        support = colour_support(red, green, (face, point))
        if (support["red_support"] is None or support["red_support"] < .5 or
                not raw_colour_connected(coloured, np.zeros_like(coloured), (face, point))):
            skipped["unproven_body_to_terminal"] += 1
            continue
        context = {"source_ref": ref, "source_pin": pin, "source_component": components[cid],
                   "visible_slot": slots[cid][choices[0]], "all_points": points,
                   "target_members": {nid: members[nid] for nid in targets},
                   "purpose": "existing_identity_visible_terminal_incidence_only"}
        record = record_contact_evidence(rgb, point, targets, context=context,
                                         blocked_boxes=list(boxes.values()), disconnect_points=barriers)
        evidence = record["evidence"]
        if not evidence.get("bounded_first_contact") or not evidence.get("contact_path_target"):
            if include_terminal_targets and evidence["state"] == "no_wired_target":
                request, reason = _terminal_request(output, rgb, ref, source, point, targets,
                    context, boxes, terminal_barriers, members, points, green, connected)
                if request is not None:
                    terminal_requests[ref] = request
                else:
                    terminal_rejected.append({"pin": ref, "reason": reason})
            skipped[evidence.get("frontier_state", evidence["state"])] += 1
            continue
        path = evidence.get("contact_path_image", [])
        if (not path or math.dist(point, path[0]) > math.sqrt(.5) + 1e-7 or
                any(other != ref and any(math.dist(p, pixel) <= 2 for pixel in path)
                    for other, p in points.items())):
            skipped["ambiguous_seed_or_competing_pin"] += 1
            continue
        target = evidence["first_contact_targets"][0]
        proposals.append({"source_net": source, "target_net": target, "pin": ref,
                          "point_unchanged": list(point), "visible_slot": slots[cid][choices[0]],
                          "body_to_terminal_support": support, "contact_record": record})
    for proposal in proposals:
        target = result["nets"][proposal["target_net"]]
        target["hyperGraph"] = "(" + ",".join([*parse_hypergraph(target["hyperGraph"], components),
                                                 proposal["pin"]]) + ")"
        del result["nets"][proposal["source_net"]]
    report = {"joins": proposals, "skipped": dict(skipped)}
    if include_terminal_targets:
        pairs, used = [], set()
        for ref, request in sorted(terminal_requests.items()):
            if ref in used:
                continue
            other = request["target_pin"]
            reverse = terminal_requests.get(other)
            if reverse is None or reverse["target_pin"] != ref:
                terminal_rejected.append({"pin": ref, "reason": "missing_reciprocal_terminal_proof"})
                continue
            keep, remove = sorted((request["source_net"], request["target_net"]))
            if keep == remove or keep not in result["nets"] or remove not in result["nets"]:
                terminal_rejected.append({"pin": ref, "reason": "terminal_net_changed"})
                continue
            merged = [*members[keep], *members[remove]]
            result["nets"][keep]["hyperGraph"] = "(" + ",".join(merged) + ")"
            del result["nets"][remove]
            pairs.append({"pins": [ref, other], "kept_net": keep, "removed_net": remove,
                          "proofs": [request["contact_record"], reverse["contact_record"]]})
            used.update((ref, other))
        report.update(terminal_pairs=pairs, terminal_rejected=terminal_rejected)
    return result, report
