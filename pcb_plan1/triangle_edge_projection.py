"""Serialize freshly validated green contact paths without changing topology."""
import copy
import math

import cv2
import numpy as np

from .edarace_bridge import parse_hypergraph
from .local_contact_evidence import contact_evidence_connectors
from .short_wire_review import collinear_coverage, colour_support, raw_colour_connected
from .topology import build_graph, project, segment_hits
from .wire import _runs, junction_dots


def _axis_path(path, start, end):
    vertices = cv2.approxPolyDP(np.asarray(path, dtype="float32").reshape(-1, 1, 2), 1., False).reshape(-1, 2)
    legs = []
    for a, b in zip(vertices, vertices[1:]):
        dx, dy = abs(float(b[0] - a[0])), abs(float(b[1] - a[1]))
        axis = 0 if dy <= 2 and dx > dy else 1 if dx <= 2 and dy > dx else None
        if axis is None or legs and legs[-1][0] == axis:
            return None
        nearby = [p for p in path if project(p, (a, b))[0] <= 1.5]
        legs.append((axis, float(np.median([p[1 - axis] for p in nearby]))))
    if not legs or abs(start[1 - legs[0][0]] - legs[0][1]) > 1 or abs(end[1 - legs[-1][0]] - legs[-1][1]) > 1:
        return None
    nodes = [list(start)]
    for left, right in zip(legs, legs[1:]):
        nodes.append([right[1], left[1]] if left[0] == 0 else [left[1], right[1]])
    nodes.append(list(end))
    return [[a, b] for a, b in zip(nodes, nodes[1:]) if math.dist(a, b) > 1e-7]


def project_triangle_contact_edges(output, perception, ground_review, contact_review, rgb, topology_settings):
    result = copy.deepcopy(output)
    report = {"added": [], "rejected": []}
    accepted = contact_review["accepted"]
    if not accepted:
        return result, report
    count = sum(row["pieces"] for row in accepted)
    base = copy.deepcopy(perception)
    base["connectors"] = base["connectors"][:-count]
    _, topo = build_graph(base, **topology_settings)
    barriers = [j["point"] for j in perception["junctions"] if j.get("connected") is False]
    barriers += [w["point"] for w in topo["warnings"] if w.get("type") == "unresolved_crossing"]
    p = rgb.astype("int16")
    green = ((p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)).astype("uint8")
    blank = np.zeros_like(green)
    for j in junction_dots(green, _runs(green, True, 7, 5), _runs(green, False, 7, 5)):
        if j["connected"] is False and not any(t.get("connected") is True and
                math.dist(t["point"], j["point"]) <= 2 for t in perception["junctions"]):
            barriers.append(j["point"])
    targets = {r["designator"]: [[r["evidence"]["contact"], r["evidence"]["contact"]]]
               for r in ground_review["updates"]}
    owners = {ref: nid for nid, net in output["nets"].items()
              for ref in parse_hypergraph(net["hyperGraph"], output["components"])}
    origin = rgb.shape[0] - (topology_settings.get("y_mode") != "continuous")
    candidates, regenerated = {}, []
    for row in accepted:
        ref = row["pin"]
        cid, number = ref.rsplit(".", 1)
        pin = perception["pins"][cid]["pin_" + number]
        start = [pin["point"]["x"], pin["point"]["y"]]
        boxes = [c["bbox"] for key, c in perception["components"].items()
                 if key != cid and c["type"] not in ("gnd", "v")]
        context = {"source_ref": ref, "source_pin": pin, "all_pins": perception["pins"],
                   "components": perception["components"], "junctions": perception["junctions"],
                   "ground_ownership": ground_review, "purpose": "observed_connector_to_observed_ground"}
        try:
            pieces = contact_evidence_connectors(row["record"], rgb, start, targets,
                                                context=context, blocked_boxes=boxes, disconnect_points=barriers)
            regenerated.extend(pieces)
            target = row["record"]["evidence"]["contact_path_target"]
            target_ref = target["target"] + ".1"
            if ref not in owners or owners.get(target_ref) != owners[ref]:
                raise ValueError("Source and target no longer share a net")
            for pcid, pnumber, expected in ((cid, number, start), (target["target"], "1", target["point"])):
                final = output["pins"][pcid]["pin_" + pnumber]["point"]
                if math.dist((final["x"], origin - final["y"]), expected) > 1e-7:
                    raise ValueError("Final terminal geometry changed")
            segments = _axis_path(row["record"]["evidence"]["contact_path_image"], start, target["point"])
            if not segments or any(colour_support(blank, green, edge)["green_support"] < .95 or
                                   not raw_colour_connected(green, blank, edge) or
                                   any(project(point, edge)[0] <= 2 for point in barriers) for edge in segments):
                raise ValueError("No supported straight green decomposition")
            candidates.setdefault(owners[ref], []).extend(segments)
        except (ValueError, KeyError) as error:
            report["rejected"].append({"pin": ref, "reason": str(error)})
    if regenerated != perception["connectors"][-count:]:
        return copy.deepcopy(output), {"added": [], "rejected": [{"reason": "Stored contact suffix changed"}]}
    for nid, proposed in candidates.items():
        existing = [[(p["x"], origin - p["y"]) for p in edge] for edge in output["nets"][nid]["edges"].values()]
        keys = {tuple(sorted(tuple(p) for p in edge)) for edge in existing}
        for edge in proposed:
            cuts = [0., 1.]
            incompatible = False
            for other in existing + proposed:
                hits = segment_hits(edge, other)
                if other in existing and len(hits) == 1 and 1e-7 < project(hits[0], other)[1] < 1 - 1e-7:
                    incompatible = True
                    break
                cuts.extend(project(point, edge)[1] for point in hits)
            if incompatible:
                report["rejected"].append({"net": nid, "reason": "Would require splitting an existing edge"})
                continue
            ts = sorted({round(t, 9) for t in cuts})
            points = [[edge[0][k] + t * (edge[1][k] - edge[0][k]) for k in (0, 1)] for t in ts]
            for a, b in zip(points, points[1:]):
                piece = [a, b]
                key = tuple(sorted(tuple(round(x, 6) for x in point) for point in piece))
                if math.dist(a, b) < .5 or key in keys or collinear_coverage(piece, existing, tolerance=1.) >= .999:
                    continue
                keys.add(key)
                edges = result["nets"][nid]["edges"]
                index = len(edges) + 1
                while "edge_" + str(index) in edges:
                    index += 1
                eid = "edge_" + str(index)
                edges[eid] = [{"x": float(x), "y": float(origin - y)} for x, y in piece]
                report["added"].append({"net": nid, "edge": eid, "image_segment": piece})
    return result, report
