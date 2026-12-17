"""Attach isolated header leads to independently recognized ground contacts."""
import copy
import math
from collections import defaultdict

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .green_wire_layer import green_wire_mask
from .pixel_branch_networks import DIRECTIONS, _prefix, propose_pixel_networks
from .pixel_network_output import render_pixel_networks
from .topology import project, segment_hits


def recover_header_grounds(output, rgb, origin, headers, ground_contacts):
    if not headers or not ground_contacts:
        return output, []
    raw, _ = green_wire_mask(rgb)
    _, regions = cv2.connectedComponents(raw.astype(np.uint8), connectivity=8)
    pixels = rgb.astype(np.int16)
    contact_ink = np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25
    points = {f"{ref}.{pin.removeprefix('pin_')}": (row["point"]["x"], origin - row["point"]["y"])
              for ref, group in output["pins"].items() for pin, row in group.items()}
    nets = output["nets"]
    membership = defaultdict(list)
    for nid, net in nets.items():
        for terminal in parse_hypergraph(net["hyperGraph"]):
            membership[terminal].append(nid)
    edges = [(nid, [(p["x"], origin - p["y"]) for p in edge])
             for nid, net in nets.items() for edge in net["edges"].values()]
    candidates = defaultdict(list)
    for header in headers:
        for pin in header["pins"]:
            terminal = f"{header['designator']}.{pin['number']}"
            if terminal not in points or membership[terminal]:
                continue
            start = points[terminal]
            x, y = map(round, pin["point"])
            side = pin.get("side", header["side"])
            dx, dy = DIRECTIONS[side]
            for step in range(1, 4):
                sx, sy = x + step * dx, y + step * dy
                if not (1 <= sx < raw.shape[1] - 1 and 1 <= sy < raw.shape[0] - 1):
                    continue
                seed = (sx, sy)
                if (raw[sy, sx] and raw[sy + dy, sx + dx] and math.dist(start, seed) <= 3
                        and _prefix(contact_ink, (x, y), seed, side, 3)):
                    candidates[int(regions[sy, sx])].append(dict(ref=terminal, point=seed, side=side))
                    break
    grounds = defaultdict(list)
    for proof in ground_contacts:
        x, y = map(round, proof["contact"])
        if not raw[y, x] or not candidates[int(regions[y, x])]:
            continue
        owners = [ref for ref, point in points.items() if math.dist(point, (x, y)) <= 2
                  and output["components"][ref.rsplit(".", 1)[0]]["type"] == "gnd"]
        if len(owners) != 1:
            continue
        owner = owners[0]
        old = membership[owner]
        if len(old) > 1 or (old and parse_hypergraph(nets[old[0]]["hyperGraph"]) != [owner]):
            continue
        side = next(side for side, direction in DIRECTIONS.items() if direction == tuple(proof["outward"]))
        grounds[int(regions[y, x])].append((dict(ref=owner, point=(x, y), side=side), old))
    result, changes = copy.deepcopy(output), []
    for region, matches in grounds.items():
        headers_on_region = candidates[region]
        if len(matches) != 1 or not 1 <= len(headers_on_region) <= 8:
            continue
        ground, old = matches[0]
        terminals = [*headers_on_region, ground]
        members = {row["ref"] for row in terminals}
        mask = regions == region
        proposal = propose_pixel_networks(mask, terminals, allow_t_junctions=True, max_traces=32)
        if not proposal["complete"] or proposal["physical_groups"] != [sorted(members)]:
            continue
        if any(row["crossings"] for row in proposal["traces"]):
            continue
        try:
            rendered = render_pixel_networks(mask, terminals, proposal)
        except ValueError:
            continue
        net = next(iter(rendered["nets"].values()))
        segments = [[(p["x"], p["y"]) for p in edge] for edge in net["edges"].values()]
        segments.extend([points[row["ref"]], row["point"]] for row in headers_on_region)
        ground_point = points[ground["ref"]]
        segments = [[ground_point if p == ground["point"] else p for p in segment]
                    for segment in segments]
        existing = old[0] if old else None
        # A pre-existing ground-only edge can cross the new junction. Replace
        # it only if the rendered routes cover its complete geometry.
        if any(not any(project(sample, segment)[0] <= 2 for segment in segments)
               for nid, edge in edges if nid == existing
               for sample in np.linspace(*edge, max(2, math.ceil(math.dist(*edge)) + 1))):
            continue
        if any(segment_hits(segment, edge) for segment in segments
               for nid, edge in edges if nid != existing):
            continue
        if any(project(point, segment)[0] <= 2 for key, point in points.items() if key not in members
               for segment in segments):
            continue
        nid = old[0] if old else next(f"NET_{n:04d}" for n in range(1, len(result["nets"]) + 2)
                                      if f"NET_{n:04d}" not in result["nets"])
        result["nets"][nid] = {"hyperGraph": net["hyperGraph"], "edges": {
            f"edge_{i}": [{"x": x, "y": origin - y} for x, y in segment]
            for i, segment in enumerate(segments, 1) if segment[0] != segment[1]}}
        changes.append(dict(net=nid, terminals=sorted(members)))
        edges = [(key, edge) for key, edge in edges if key != nid]
        edges.extend((nid, segment) for segment in segments)
    return (result, changes) if changes else (output, [])
