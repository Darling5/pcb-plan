"""Exclude independently observed capacitor-internal leads from edge output."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .capacitor_geometry import find_capacitor_plates
from .edarace_bridge import parse_hypergraph
from .power import _red_mask
from .symbol_ownership import enclosure_evidence
from .visible_ic_pins import _horizontal_leads


def _inside_lead(point, start, tip, tolerance=2):
    vector = np.asarray(tip, dtype=float) - start
    length = float(np.linalg.norm(vector))
    if length == 0:
        return False
    direction = vector / length
    delta = np.asarray(point, dtype=float) - start
    along = float(delta @ direction)
    cross = abs(float(delta[0] * direction[1] - delta[1] * direction[0]))
    return -tolerance <= along <= length + tolerance and cross <= tolerance


def _thin_red_lead(red, green, start, tip, vertical):
    """Reject gaps, green crossings and red branches away from plate/tip."""
    axis = 1 if vertical else 0
    cross = 1 - axis
    lo, hi = sorted((round(start[axis]), round(tip[axis])))
    centre = round((start[cross] + tip[cross]) / 2)
    mask, wires = (red.T, green.T) if vertical else (red, green)
    if hi - lo < 8 or centre < 8 or centre + 8 >= mask.shape[0]:
        return False
    for x in range(lo + 3, hi - 2):
        if not mask[centre - 2:centre + 3, x].any():
            return False
        if (mask[centre - 8:centre - 3, x].any() or
                mask[centre + 4:centre + 9, x].any() or
                wires[centre - 3:centre + 4, x].any()):
            return False
    return True


def exclude_capacitor_internal_edges(output, rgb, y_origin):
    """Change edges only; existing pins must match both visible lead tips."""
    result = copy.deepcopy(output)
    components = output["components"]
    members = {nid: parse_hypergraph(net.get("hyperGraph"), components)
               for nid, net in output["nets"].items()}
    owners = defaultdict(set)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].add(nid)
    all_points = {cid + "." + number.removeprefix("pin_"):
                  (pin["point"]["x"], y_origin - pin["point"]["y"])
                  for cid, group in output["pins"].items() for number, pin in group.items()}
    plates, red = find_capacitor_plates(rgb), _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    possible = {}
    for cid, item in components.items():
        if item.get("type") != "c" or len(output["pins"].get(cid, {})) != 2:
            continue
        a, b, c, d = item["bbox"]
        centre = ((a + c) / 2, y_origin - (b + d) / 2)
        choices = [i for i, plate in enumerate(plates) if math.dist(plate["centre"], centre) <= 10]
        if len(choices) == 1:
            possible[cid] = choices[0]
    plate_claims = Counter(possible.values())
    proposals = defaultdict(list)
    reasons = Counter()
    edge_copies = Counter(tuple(sorted((p["x"], p["y"]) for p in edge))
                          for net in output["nets"].values() for edge in net["edges"].values())
    for cid, plate_index in possible.items():
        plate = plates[plate_index]
        if plate_claims[plate_index] != 1 or enclosure_evidence(rgb, plate["bbox"]):
            reasons["ambiguous_plate_ownership"] += 1
            continue
        a, b, c, d = plate["bbox"]
        vertical = plate["orientation"] == "v"
        box = [b, a, d, c] if vertical else [a, b, c, d]
        mask = red.T if vertical else red
        ends = [_horizontal_leads(mask, box, side) for side in ("left", "right")]
        if any(len(side) != 1 for side in ends) or abs(ends[0][0][1] - ends[1][0][1]) > 2:
            reasons["no_unique_aligned_leads"] += 1
            continue
        tips = [[y, x] if vertical else [x, y] for side in ends for x, y in side]
        refs = [cid + "." + n.removeprefix("pin_") for n in output["pins"][cid]]
        matches = [[i for i, tip in enumerate(tips) if math.dist(all_points[ref], tip) <= 3]
                   for ref in refs]
        if any(len(m) != 1 for m in matches) or matches[0] == matches[1]:
            reasons["pins_not_visible_tips"] += 1
            continue
        for ref, match in zip(refs, matches):
            side = match[0]
            tip = tips[side]
            start = ([tip[0], b if side == 0 else d] if vertical else
                     [a if side == 0 else c, tip[1]])
            if len(owners[ref]) != 1 or not _thin_red_lead(red, green, start, tip, vertical):
                reasons["nonunique_net_or_unproven_thin_lead"] += 1
                continue
            if any(other != ref and _inside_lead(point, start, tip)
                   for other, point in all_points.items()):
                reasons["competing_pin"] += 1
                continue
            nid = next(iter(owners[ref]))
            for eid, edge in output["nets"][nid]["edges"].items():
                points = [(p["x"], y_origin - p["y"]) for p in edge]
                if (len(points) == 2 and math.dist(*points) > 0 and
                        edge_copies[tuple(sorted((p["x"], p["y"]) for p in edge))] == 1 and
                        all(_inside_lead(p, start, tip) for p in points)):
                    proposals[nid, eid].append({"component": cid, "pin": ref,
                                               "plate_bbox": plate["bbox"],
                                               "lead_start": start, "lead_tip": tip})
    removed = []
    for (nid, eid), evidence in proposals.items():
        if len(evidence) != 1:
            reasons["competing_edge_owner"] += 1
            continue
        edge = result["nets"][nid]["edges"].pop(eid)
        removed.append({"net": nid, "edge": eid, "before": edge, **evidence[0]})
    return result, {"removed": removed, "skipped": dict(reasons),
                    "components_pins_net_members_unchanged": True}
