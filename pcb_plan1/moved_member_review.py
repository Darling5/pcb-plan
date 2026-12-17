"""Reassign stale moved-pin membership, without rebuilding or merging networks."""
import copy
import math
from collections import Counter

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .isolated_pin_review import no_connect_cross
from .local_contact_evidence import local_contact_evidence
from .partial_pin_review import lead_slots
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def reassign_moved_members(output, perception, rgb, y_origin):
    """Require changed geometry, body ownership and a unique direct raw contact.

    Only a member of a wired multi-member source can move. An unchanged pin,
    logical-label group, NC cross or still-direct source contact is not reviewed.
    The caller must provide the actual pregraph perception, not synthesized pins.
    """
    result = copy.deepcopy(output)
    if perception.get("logical_groups") or "junctions" not in perception:
        return result, {"moves": [], "skipped": {"missing_or_logical_context": 1}}
    components = output["components"]
    members = {nid: parse_hypergraph(net["hyperGraph"], components)
               for nid, net in output["nets"].items()}
    counts = Counter(ref for refs in members.values() for ref in refs)
    points = {cid + "." + key.removeprefix("pin_"):
              (pin["point"]["x"], y_origin - pin["point"]["y"])
              for cid, group in output["pins"].items() for key, pin in group.items()}
    targets = {nid: [[(p["x"], y_origin - p["y"]) for p in edge]
                     for edge in net["edges"].values()]
               for nid, net in output["nets"].items() if net["edges"] and members[nid]}
    boxes = {cid: [c["bbox"][0], y_origin - c["bbox"][3],
                   c["bbox"][2], y_origin - c["bbox"][1]] for cid, c in components.items()}
    barriers = [j["point"] if isinstance(j["point"], list) else
                (j["point"]["x"], j["point"]["y"])
                for j in perception["junctions"] if j.get("connected") is False]
    red = _red_mask(rgb)
    slots = {cid: lead_slots({"bbox": boxes[cid]}, red) for cid, c in components.items()
             if c["type"] == "box"}
    complete = {cid: lead_slots({"bbox": boxes[cid]}, red, require_complete=True) for cid in slots}
    pixel = rgb.astype("int16")
    green = ((pixel[:, :, 1] > pixel[:, :, 0] + 25) &
             (pixel[:, :, 1] > pixel[:, :, 2] + 25))
    coloured = ((np.maximum(pixel[:, :, 0], pixel[:, :, 1]) > pixel[:, :, 2] + 25) &
                (pixel.max(axis=2) - pixel.min(axis=2) > 25))
    blank = np.zeros_like(coloured)
    proposals, skipped = [], Counter()
    for source, refs in members.items():
        if source not in targets or len(refs) < 2:
            continue
        for ref in refs:
            resolved = split_ref(ref, components)
            if resolved is None or counts[ref] != 1 or ref not in points:
                continue
            cid, number = resolved
            old = perception.get("pins", {}).get(cid, {}).get("pin_" + number)
            pin = output["pins"][cid]["pin_" + number]
            if components[cid]["type"] != "box" or not old or old.get("pinname") != pin.get("pinname"):
                continue
            name = str(pin.get("pinname", "")).upper().replace(" ", "")
            if not name or name in {"NC", "N/C", "DNC", "NO_CONNECT"}:
                skipped["no_connect_or_unlabelled"] += 1
                continue
            point = points[ref]
            previous = (old["point"]["x"], old["point"]["y"])
            if math.dist(point, previous) <= .5:
                continue
            choices = [slot for slot in slots[cid] if math.dist(slot["point"], point) <= 3]
            if (len(choices) != 1 or choices[0] not in complete[cid] or
                    any(other != ref and other.startswith(cid + ".") and
                        math.dist(p, choices[0]["point"]) <= 3 for other, p in points.items())):
                skipped["not_unique_complete_visible_lead"] += 1
                continue
            if min(project(point, edge)[0] for edge in targets[source]) <= 5:
                skipped["source_still_direct"] += 1
                continue
            if no_connect_cross(rgb, point, reject_ambiguous=True) is not None:
                skipped["no_connect_cross"] += 1
                continue
            face = body_end(point, boxes[cid])
            if face is None:
                continue
            support = colour_support(red, green, (face, point))
            if (support["red_support"] is None or support["red_support"] < .5 or
                    not raw_colour_connected(coloured, blank, (face, point)) or
                    any(project(barrier, (face, point))[0] <= 2 for barrier in barriers)):
                skipped["unproven_or_blocked_lead"] += 1
                continue
            evidence = local_contact_evidence(
                rgb, point, targets,
                blocked_boxes=list(boxes.values()), disconnect_points=barriers)
            if evidence["state"] != "unique_local_target":
                skipped["no_unique_raw_contact"] += 1
                continue
            target = evidence["targets"][0]
            distance, _, nearest = min((project(point, edge) for edge in targets[target]),
                                       key=lambda item: item[0])
            if (target == source or distance > 2 or
                    any(other != ref and (math.dist(p, point) <= 2 or math.dist(p, nearest) <= 2)
                        for other, p in points.items()) or
                    not raw_colour_connected(coloured, blank, (point, nearest))):
                skipped["not_direct_or_competing_contact"] += 1
                continue
            x, y = map(round, nearest)
            if not (1 <= x < rgb.shape[1] - 1 and 1 <= y < rgb.shape[0] - 1 and
                    green[y - 1:y + 2, x - 1:x + 2].any()):
                skipped["no_green_contact"] += 1
                continue
            proposals.append({"pin": ref, "source_net": source, "target_net": target,
                              "previous_point": list(previous), "point_unchanged": list(point),
                              "body_to_terminal_support": support,
                              "direct_contact": list(nearest), "local_evidence": evidence})
    # Plan against immutable input. Reject a batch that would empty a source or
    # exchange members through a target that is itself losing members.
    departing = Counter(row["source_net"] for row in proposals)
    accepted = [row for row in proposals if departing[row["source_net"]] < len(members[row["source_net"]])
                and row["target_net"] not in departing]
    for row in accepted:
        source, target, ref = row["source_net"], row["target_net"], row["pin"]
        source_refs = parse_hypergraph(result["nets"][source]["hyperGraph"], components)
        target_refs = parse_hypergraph(result["nets"][target]["hyperGraph"], components)
        result["nets"][source]["hyperGraph"] = "(" + ",".join(r for r in source_refs if r != ref) + ")"
        result["nets"][target]["hyperGraph"] = "(" + ",".join([*target_refs, ref]) + ")"
    return result, {"moves": accepted, "skipped": dict(skipped)}
