"""Reconcile moved, isolated IC pins using visible contact evidence only."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def reconcile_moved_pin_contacts(output, perception, rgb, y_origin):
    """Keep existing multi-member networks and all points/edges unchanged.

    The perception snapshot is evidence of a late coordinate change, not a
    replacement graph: only an empty-edge singleton can move to a wired net.
    """
    result = copy.deepcopy(output)
    components = output["components"]
    members = {nid: parse_hypergraph(net.get("hyperGraph"), components)
               for nid, net in output["nets"].items()}
    owners = defaultdict(set)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].add(nid)
    pixel = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (pixel[:, :, 1] > pixel[:, :, 0] + 25) & (pixel[:, :, 1] > pixel[:, :, 2] + 25)
    # Include brown antialias transitions without bridging gaps or gray text.
    coloured = ((np.maximum(pixel[:, :, 0], pixel[:, :, 1]) > pixel[:, :, 2] + 25)
                & (pixel.max(axis=2) - pixel.min(axis=2) > 25))
    blank = np.zeros_like(coloured)
    barriers = [tuple(j["point"]) if isinstance(j["point"], list)
                else (j["point"]["x"], j["point"]["y"])
                for j in perception.get("junctions", []) if j.get("connected") is False]
    points = {}
    for cid, group in output.get("pins", {}).items():
        for key, pin in group.items():
            p = pin["point"]
            points[cid + "." + key.removeprefix("pin_")] = (p["x"], p["y"])

    proposals, skipped = [], Counter()
    for source, refs in members.items():
        if len(refs) != 1 or output["nets"][source].get("edges") != {}:
            continue
        ref = refs[0]
        resolved = split_ref(ref, components)
        if resolved is None or len(owners[ref]) != 1 or ref not in points:
            continue
        cid, number = resolved
        old = perception.get("pins", {}).get(cid, {}).get("pin_" + number)
        pin = output["pins"][cid]["pin_" + number]
        if components[cid].get("type") != "box" or old is None:
            continue
        if str(pin.get("pinname", "")).upper().replace(" ", "") in {"NC", "N/C", "DNC", "NO_CONNECT"}:
            skipped["no_connect"] += 1
            continue
        world = points[ref]
        point = (world[0], y_origin - world[1])
        previous = (old["point"]["x"], old["point"]["y"])
        if not .5 < math.dist(point, previous) <= 15:
            skipped["not_local_coordinate_update"] += 1
            continue
        if any(other != ref and math.dist(world, p) <= 2 for other, p in points.items()):
            skipped["competing_pin"] += 1
            continue
        candidates = []
        for nid, net in output["nets"].items():
            if nid == source:
                continue
            for edge in net.get("edges", {}).values():
                segment = [(p["x"], p["y"]) for p in edge]
                distance, _, nearest = project(world, segment)
                if distance <= 2:
                    candidates.append((nid, nearest))
        targets = {nid for nid, _ in candidates}
        if len(targets) != 1 or not members[next(iter(targets))]:
            skipped["no_unique_wired_target"] += 1
            continue
        target = next(iter(targets))
        contacts = [(p[0], y_origin - p[1]) for _, p in candidates]
        a, b, c, d = components[cid]["bbox"]
        end = body_end(point, (a, y_origin - d, c, y_origin - b))
        if end is None:
            skipped["no_body_lead"] += 1
            continue
        if any(project(barrier, (point, end))[0] <= 2 or
               any(math.dist(barrier, contact) <= 2 for contact in contacts)
               for barrier in barriers):
            skipped["explicit_disconnection"] += 1
            continue
        support = colour_support(red, green, (point, end))
        if (support["red_support"] is None or support["red_support"] < .5 or
                not raw_colour_connected(coloured, blank, (point, end))):
            skipped["disconnected_or_nonred_lead"] += 1
            continue
        good_contacts = []
        for contact in contacts:
            x, y = map(round, contact)
            if not (1 <= x < rgb.shape[1] - 1 and 1 <= y < rgb.shape[0] - 1):
                continue
            if green[y - 1:y + 2, x - 1:x + 2].any() and raw_colour_connected(
                    coloured, blank, (point, contact)):
                good_contacts.append(contact)
        if not good_contacts:
            skipped["no_raw_wire_contact"] += 1
            continue
        proposals.append({"source_net": source, "target_net": target, "pin": ref,
                          "previous_point": list(previous), "point": list(point)})

    for proposal in proposals:
        target = result["nets"][proposal["target_net"]]
        refs = parse_hypergraph(target["hyperGraph"], components)
        target["hyperGraph"] = "(" + ",".join([*refs, proposal["pin"]]) + ")"
        del result["nets"][proposal["source_net"]]
    return result, {"joins": proposals, "nets_joined": len(proposals), "skipped": dict(skipped)}
