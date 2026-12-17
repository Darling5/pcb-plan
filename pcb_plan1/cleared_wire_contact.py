"""Propose raw-green continuations through proven overlapping ground regions."""
from collections import Counter, defaultdict, deque
import math

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .ground_geometry import _horizontal_ground_candidates, overlapping_ground_boxes
from .power import _red_mask
from .topology import project


def ground_regions(rgb, components, origin, min_extent):
    red = _red_mask(rgb).astype(np.uint8) * 255
    candidates = [box for box, _ in _horizontal_ground_candidates(red)]
    rotated = cv2.rotate(red, cv2.ROTATE_90_CLOCKWISE)
    height = rgb.shape[0]
    candidates.extend([b[1], height - b[2], b[3], height - b[0]]
                      for b, _ in _horizontal_ground_candidates(rotated))
    detected = [{"type": "gnd", "bbox": [c["bbox"][0], origin - c["bbox"][3],
                 c["bbox"][2], origin - c["bbox"][1]], "id": cid}
                for cid, c in components.items() if c["type"] == "gnd"]
    choices = {d["id"]: [i for i, box in enumerate(candidates)
                         if max(abs(a - b) for a, b in zip(box, d["bbox"])) <= 3]
               for d in detected}
    claims = Counter(i for values in choices.values() for i in values)
    proven = [d for d in detected if len(choices[d["id"]]) == 1 and
              claims[choices[d["id"]][0]] == 1]
    return overlapping_ground_boxes(proven, min_extent), {d["id"] for d in proven}


def green_path(green, start, stop):
    if math.dist(start, stop) > 4096:
        return []
    left, top = max(0, math.floor(min(start[0], stop[0])) - 2), max(0, math.floor(min(start[1], stop[1])) - 2)
    right = min(green.shape[1], math.ceil(max(start[0], stop[0])) + 3)
    bottom = min(green.shape[0], math.ceil(max(start[1], stop[1])) + 3)
    local = green[top:bottom, left:right]
    corridor = np.zeros(local.shape, dtype=np.uint8)
    a, b = tuple(round(v - o) for v, o in zip(start, (left, top))), tuple(round(v - o) for v, o in zip(stop, (left, top)))
    cv2.line(corridor, a, b, 1, 3)
    ink = local & (corridor > 0)
    if not ink[a[1], a[0]] or not ink[b[1], b[0]]:
        return []
    parents, queue = {a: None}, deque([a])
    while queue:
        x, y = queue.popleft()
        if (x, y) == b:
            path = [(x, y)]
            while parents[path[-1]] is not None:
                path.append(parents[path[-1]])
            return [[x + left, y + top] for x, y in reversed(path)]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (x + dx, y + dy)
                if (0 <= q[0] < ink.shape[1] and 0 <= q[1] < ink.shape[0] and
                        q not in parents and ink[q[1], q[0]]):
                    parents[q] = (x, y)
                    queue.append(q)
    return []


def propose_cleared_contacts(output, rgb, origin, *, junctions=None, min_extent=45):
    """Evidence only. Does not authorize merging or change any output fields."""
    if junctions is None:
        return {"proposals": [], "rejected": {"missing_junction_snapshot": 1}}
    components = output["components"]
    regions, proven = ground_regions(rgb, components, origin, min_extent)
    if not regions:
        return {"proposals": [], "rejected": {"no_proven_overlap_region": 1}}
    boxes = {cid: [c["bbox"][0], origin - c["bbox"][3], c["bbox"][2], origin - c["bbox"][1]]
             for cid, c in components.items()}
    points = {cid + "." + key.removeprefix("pin_"): [p["point"]["x"], origin - p["point"]["y"]]
              for cid, group in output["pins"].items() for key, p in group.items()}
    owners = defaultdict(list)
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net["hyperGraph"], components):
            owners[ref].append(nid)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    barriers = [j["point"] for j in junctions if j.get("connected") is False]
    rows, rejected = [], Counter()
    for ref, point in points.items():
        if len(owners[ref]) != 1:
            continue
        source = owners[ref][0]
        net = output["nets"][source]
        if net["edges"] or parse_hypergraph(net["hyperGraph"], components) != [ref]:
            continue
        cid, key = next((c, k) for c, group in output["pins"].items() for k in group
                        if c + "." + k.removeprefix("pin_") == ref)
        name = str(output["pins"][cid][key].get("pinname", "")).upper().replace(" ", "")
        if components[cid]["type"] != "box" or not name or name in {"NC", "N/C", "DNC", "NO_CONNECT"}:
            continue
        candidates = []
        for nid, target in output["nets"].items():
            if not parse_hypergraph(target["hyperGraph"], components):
                continue
            for edge_id, edge in target["edges"].items():
                ends = [[p["x"], origin - p["y"]] for p in edge]
                if min(abs(ends[0][i] - ends[1][i]) for i in (0, 1)) > 1:
                    continue
                distance, _, nearest = project(point, ends)
                if distance < 3 or not any(math.dist(nearest, p) <= 1e-6 for p in ends):
                    continue
                axis = 0 if abs(ends[0][0] - ends[1][0]) > abs(ends[0][1] - ends[1][1]) else 1
                if abs(point[1 - axis] - nearest[1 - axis]) > 1.5:
                    continue
                path = green_path(green, point, nearest)
                if not path or not any(any(a <= x <= c and b <= y <= d for x, y in path)
                                       for a, b, c, d in regions):
                    continue
                if any(any(a - 1 <= x <= c + 1 and b - 1 <= y <= d + 1 for x, y in path)
                       for other, (a, b, c, d) in boxes.items() if other not in proven):
                    rejected["other_symbol_core"] += 1
                    continue
                if any(any(math.dist(p, q) <= 2 for q in path) for other, p in points.items() if other != ref):
                    rejected["third_pin_on_path"] += 1
                    continue
                if any(any(math.dist(p, q) <= 2 for q in path) for p in barriers):
                    rejected["disconnect_marker"] += 1
                    continue
                candidates.append({"pin": ref, "source_net": source, "target_net": nid,
                                   "edge": edge_id, "point": point, "target_point": list(nearest),
                                   "path": path, "proven_ground_ids": sorted(proven)})
        if len(candidates) == 1:
            rows.extend(candidates)
        elif candidates:
            rejected["multiple_targets"] += 1
    return {"proposals": rows, "rejected": dict(rejected),
            "boundary": "Raw-green and typed-ground evidence only; lead ownership and edge-intersection review still required."}
