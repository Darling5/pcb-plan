"""Attach observed one-sided connector pins with local wire witnesses."""
import copy
from collections import defaultdict
from itertools import combinations
import math

from .connector_attachment_evidence import inspect_contacts
from .edarace_bridge import parse_hypergraph


def _overlaps(first, second):
    a, b, c, d = first
    x, y, z, w = second
    return min(c, z) > max(a, x) and min(d, w) > max(b, y)


def append_one_sided_connectors(output, rgb, origin, proposals, *, box_origin=None):
    box_origin = origin if box_origin is None else box_origin
    result = copy.deepcopy(output)
    changes = []
    measured = []
    for proposal in proposals:
        ref = proposal["designator"]
        if ref in result["components"]:
            continue
        a, b, c, d = proposal["bbox"]
        box = [a, box_origin-d, c, box_origin-b]
        if any(_overlaps(box, part["bbox"]) for part in output["components"].values()
               if part["type"] not in {"v", "gnd"}):
            continue
        pins = proposal["pins"]
        if all(p["point"][0] < a for p in pins):
            side = "left"
        elif all(p["point"][0] > c for p in pins):
            side = "right"
        else:
            continue
        existing = [(p["point"]["x"], origin-p["point"]["y"])
                    for group in result["pins"].values() for p in group.values()]
        if any(math.dist(pin["point"], p) <= 2 for pin in pins for p in existing):
            continue
        evidence = inspect_contacts(output, rgb, pins, side, origin)["contacts"]
        contacts = defaultdict(list)
        for row in evidence:
            if len(row["local_edge_owners"]) == len(row["raw_regions"]) == 1:
                contacts[row["local_edge_owners"][0]].append(row)
        measured.append((ref, box, pins, contacts))

    ambiguous = set()
    for first, second in combinations(measured, 2):
        if (first[0] == second[0] or _overlaps(first[1], second[1]) or
                any(math.dist(p["point"], q["point"]) <= 2 for p in first[2] for q in second[2])):
            ambiguous.update((first[0], second[0]))
    measured = [row for row in measured if row[0] not in ambiguous]
    if not measured:
        return output, []

    ground_nets = {nid for nid, net in output["nets"].items()
                   if any(output["components"][member.rsplit(".", 1)[0]]["type"] == "gnd"
                          for member in parse_hypergraph(net["hyperGraph"], output["components"]))}
    blocked_ground = any(
        nid in ground_nets and len({row["raw_regions"][0] for row in rows}) > 1
        for _, _, _, contacts in measured for nid, rows in contacts.items())
    for ref, box, pins, contacts in measured:
        attached = {}
        for nid, rows in contacts.items():
            # A single electrical owner spanning multiple disconnected local
            # pixel regions may have absorbed a frame wall or an ambiguous X.
            if len({row["raw_regions"][0] for row in rows}) != 1:
                continue
            if blocked_ground and nid in ground_nets:
                continue
            for row in rows:
                if row["local_owner_witnessed"] and row["region_terminal_owners"] == [nid]:
                    attached[row["number"]] = nid
        if len(attached) < 5:
            continue
        result["components"][ref] = {"Name": ref, "name": ref, "type": "box",
                                     "value": None, "bbox": box}
        result["pins"][ref] = {}
        for pin in pins:
            number = pin["number"]
            x, y = pin["point"]
            result["pins"][ref]["pin_"+number] = {"pinname": pin["name"],
                                                  "point": {"x": x, "y": origin-y}}
            if number in attached:
                net = result["nets"][attached[number]]
                members = parse_hypergraph(net["hyperGraph"], result["components"])
                net["hyperGraph"] = "(" + ",".join([*members, ref+"."+number]) + ")"
        changes.append({"component": ref, "pins": len(pins), "attachments": attached})
    return (result, changes) if changes else (output, [])
