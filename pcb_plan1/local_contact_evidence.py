"""Bounded raw-pixel contact evidence; never edits predictions or emits wires."""
import math
import hashlib
import json
import copy
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .io_utils import require
from .topology import build_graph, project


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _contact_dependencies(rgb, point, targets, context, bounds, blocked_boxes,
                          disconnect_points, radius):
    require(isinstance(context, dict) and bool(context), "Explicit contact identity/ownership context required")
    left, top, right, bottom = bounds
    return {"context_sha256": _json_digest(context),
            "geometry_sha256": _json_digest({"point": point, "targets": targets,
                                            "blocked_boxes": blocked_boxes,
                                            "disconnect_points": disconnect_points, "radius": radius}),
            "image_shape": list(rgb.shape), "image_dtype": str(rgb.dtype),
            "crop_sha256": hashlib.sha256(rgb[top:bottom, left:right].tobytes()).hexdigest(),
            "bounds": list(bounds), "opencv": cv2.__version__, "numpy": np.__version__,
            "sources": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("local_contact_evidence.py", "topology.py")}}


def record_contact_evidence(rgb, point, targets, *, context, blocked_boxes=(),
                            disconnect_points=(), radius=48):
    """Freeze local evidence and explicit caller-owned identity/ownership inputs.

    All supplied geometry is bound conservatively, not only the winning target.
    This is a cache-validity record, not authentication or ownership inference.
    """
    evidence = local_contact_evidence(rgb, point, targets, blocked_boxes=blocked_boxes,
                                      disconnect_points=disconnect_points, radius=radius,
                                      stop_at_targets=True, include_path=True)
    return {"schema": "contact-evidence-v1", "evidence": evidence,
            "evidence_sha256": _json_digest(evidence),
            "dependencies": _contact_dependencies(rgb, point, targets, context, evidence["bounds"],
                                                   blocked_boxes, disconnect_points, radius)}


def contact_evidence_connectors(record, rgb, point, targets, *, context,
                                blocked_boxes=(), disconnect_points=(), radius=48):
    """Return current evidence as non-emitted connectors; reject stale records.

    The caller must still authorize the contact using its complete symbol and
    electrical context. These connectors do not authorize a network merge.
    """
    require(record.get("schema") == "contact-evidence-v1", "Unknown contact evidence schema")
    evidence = record["evidence"]
    require(record.get("evidence_sha256") == _json_digest(evidence), "Contact evidence changed")
    expected = _contact_dependencies(rgb, point, targets, context, evidence["bounds"],
                                     blocked_boxes, disconnect_points, radius)
    require(record.get("dependencies") == expected, "Stale contact evidence; revalidation required")
    path = evidence.get("contact_path_image", [])
    target = evidence.get("contact_path_target")
    require(evidence.get("bounded_first_contact") and len(path) > 1 and target,
            "No complete bounded contact path")
    require(math.dist(point, path[0]) <= math.sqrt(.5) + 1e-7,
            "Contact seed requires more than raster quantization")
    points = [list(point), *path, list(target["point"])]
    return [[list(a), list(b)] for a, b in zip(points, points[1:]) if a != b]


def _graph_contact_inputs(raw, baseline, source, authorization, settings):
    require(isinstance(authorization, dict) and bool(authorization),
            "Upstream contact authorization required")
    cid, number = source
    pin = raw["pins"][cid][number]
    point = [pin["point"]["x"], pin["point"]["y"]]
    origin = raw["image_size"][1] - (settings.get("y_mode", "pixel_index") != "continuous")
    targets = {nid: [[(p["x"], origin - p["y"]) for p in edge]
                     for edge in net["edges"].values()]
               for nid, net in baseline["nets"].items() if net["edges"]}
    context = {"source": list(source), "authorization": authorization,
               "components": raw["components"], "source_pin": pin,
               "target_members": {nid: baseline["nets"][nid]["hyperGraph"] for nid in targets},
               "logical_groups": raw.get("logical_groups", []), "topology_settings": settings}
    barriers = [j["point"] if isinstance(j["point"], list) else
                [j["point"]["x"], j["point"]["y"]]
                for j in raw.get("junctions", []) if j["connected"] is False]
    return point, targets, {"context": context,
                             "blocked_boxes": [c["bbox"] for c in raw["components"].values()],
                             "disconnect_points": barriers}


def record_graph_contact(raw, rgb, source, *, authorization, topology_settings=None, radius=48):
    """Capture an upstream-authorized contact against an unaugmented graph.

    The caller supplies ownership authorization, not GT or final net membership.
    Base connectors must not already contain evidence-derived paths.
    """
    require(raw["image_size"] == [rgb.shape[1], rgb.shape[0]], "Graph/image size mismatch")
    settings = dict(topology_settings or {})
    baseline, _ = build_graph(raw, **settings)
    point, targets, inputs = _graph_contact_inputs(raw, baseline, source, authorization, settings)
    return {"schema": "graph-contact-v1", "source": list(source),
            "authorization": copy.deepcopy(authorization), "radius": radius,
            "record": record_contact_evidence(rgb, point, targets, radius=radius, **inputs)}


def rebuild_graph_with_contacts(raw, rgb, records, *, topology_settings=None):
    """Rebuild from base state plus current evidence; stale paths are withdrawn.

    This does not auto-authorize or re-record expired contacts. Callers must
    repeat their ownership/contact review before replacing a rejected record.
    """
    require(raw["image_size"] == [rgb.shape[1], rgb.shape[0]], "Graph/image size mismatch")
    settings = dict(topology_settings or {})
    baseline, baseline_report = build_graph(raw, **settings)
    requests = list(records)
    counts = Counter(tuple(r.get("source", [])) for r in requests)
    accepted, rejected, connectors = [], [], []
    for entry in requests:
        try:
            require(entry.get("schema") == "graph-contact-v1", "Unknown graph contact schema")
            source = entry["source"]
            require(counts[tuple(source)] == 1, "Duplicate source contact records")
            point, targets, inputs = _graph_contact_inputs(
                raw, baseline, source, entry["authorization"], settings)
            additions = contact_evidence_connectors(entry["record"], rgb, point, targets,
                                                     radius=entry["radius"], **inputs)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            rejected.append({"source": entry.get("source"), "reason": str(error)})
            continue
        connectors.extend(additions)
        accepted.append({"source": list(source), "connectors": len(additions)})
    if connectors:
        updated = copy.deepcopy(raw)
        updated["connectors"] = [*updated.get("connectors", []), *connectors]
        output, report = build_graph(updated, **settings)
    else:
        output, report = baseline, baseline_report
    report["contact_evidence"] = {"accepted": accepted, "rejected": rejected}
    return output, report


def _first_contact_path(branch, target_ink, goal, point, offset):
    px, py = point
    candidates = [(int(y), int(x)) for y, x in np.argwhere(branch)
                  if abs(x - round(px)) <= 1 and abs(y - round(py)) <= 1]
    if not candidates:
        return []
    start = min(candidates, key=lambda p: ((p[1] - px) ** 2 + (p[0] - py) ** 2, p))
    parents = {start: None}
    queue = deque([start])
    height, width = branch.shape
    while queue:
        current = queue.popleft()
        y, x = current
        if goal[y, x]:
            path = []
            while current is not None:
                cy, cx = current
                path.append([cx + offset[0], cy + offset[1]])
                current = parents[current]
            return path[::-1]
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                       (0, 1), (1, -1), (1, 0), (1, 1)):
            neighbor = (y + dy, x + dx)
            ny, nx = neighbor
            if (0 <= ny < height and 0 <= nx < width and neighbor not in parents
                    and (branch[ny, nx] or target_ink[ny, nx])):
                parents[neighbor] = (y, x)
                queue.append(neighbor)
    return []


def local_contact_evidence(rgb, point, targets, *, blocked_boxes=(), disconnect_points=(), radius=48,
                           stop_at_targets=False, include_path=False):
    """Find local target contact through raw colored ink, allowing bends.

    Targets are named sets of image-coordinate segments. Uniqueness is local,
    not proof of global network membership or symbol ownership.
    Optional paths retain raw ink pixels and a separate subpixel target mapping;
    they are evidence, not emitted edges or permission to merge networks.
    """
    require(isinstance(radius, int) and not isinstance(radius, bool) and 4 <= radius <= 128,
            "Contact radius must be an integer in [4,128]")
    require(not include_path or stop_at_targets, "Contact paths require first-contact validation")
    require(len(point) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                  and math.isfinite(v) for v in point), "Invalid seed point")
    height, width = rgb.shape[:2]
    px, py = map(float, point)
    require(0 <= px < width and 0 <= py < height, "Seed outside image")
    left, top = max(0, math.floor(px) - radius), max(0, math.floor(py) - radius)
    right, bottom = min(width, math.ceil(px) + radius + 1), min(height, math.ceil(py) + radius + 1)
    pixels = rgb[top:bottom, left:right].astype(np.int16)
    ink = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25)
           & (pixels.max(axis=2) - pixels.min(axis=2) > 25)).astype(np.uint8)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    for a, b, c, d in blocked_boxes:
        x1, y1 = max(0, math.floor(a) - left - 1), max(0, math.floor(b) - top - 1)
        x2, y2 = min(ink.shape[1], math.ceil(c) - left + 2), min(ink.shape[0], math.ceil(d) - top + 2)
        if x1 < x2 and y1 < y2:
            ink[y1:y2, x1:x2] = 0
    for x, y in disconnect_points:
        cv2.circle(ink, (round(x - left), round(y - top)), 2, 0, -1)
    _, labels = cv2.connectedComponents(ink, connectivity=8)
    x, y = round(px - left), round(py - top)
    seeds = set(np.unique(labels[max(0, y - 1):y + 2, max(0, x - 1):x + 2])) - {0}
    report = {"state": "missing_seed", "targets": [], "bounds": [left, top, right, bottom],
              "boundary": "Local contact evidence only; no prediction or network update."}
    if stop_at_targets:
        report.update({"bounded_first_contact": False, "frontier_state": "unresolved_seed_or_colour"})
    if len(seeds) != 1:
        report["state"] = "ambiguous_seed" if seeds else "missing_seed"
        return report
    region = labels == next(iter(seeds))
    report.update({"region_pixels": int(region.sum()), "green_pixels": int((region & green).sum()),
                   "region_touches_boundary": bool(region[0].any() or region[-1].any() or
                                                   region[:, 0].any() or region[:, -1].any())})
    if report["green_pixels"] < 3:
        report["state"] = "no_wire_colour"
        return report
    target_masks = {}
    target_cores = {}
    for name, segments in targets.items():
        contact = np.zeros_like(ink)
        core = np.zeros_like(ink) if include_path else None
        for a, b in segments:
            cv2.line(contact, (round(a[0] - left), round(a[1] - top)),
                     (round(b[0] - left), round(b[1] - top)), 1, thickness=3)
            if include_path:
                cv2.line(core, (round(a[0] - left), round(a[1] - top)),
                         (round(b[0] - left), round(b[1] - top)), 1, thickness=1)
        if (region & (contact > 0)).any():
            report["targets"].append(name)
        if stop_at_targets:
            target_masks[name] = contact > 0
        if include_path:
            target_cores[name] = core > 0
    report["targets"].sort()
    report["state"] = ("unique_local_target" if len(report["targets"]) == 1 else
                       "ambiguous_targets" if report["targets"] else "no_wired_target")
    if stop_at_targets:
        if report["state"] != "unique_local_target":
            report["frontier_state"] = "unresolved_target_identity"
            return report
        absorbing = np.zeros_like(ink, dtype=bool)
        for mask in target_masks.values():
            absorbing |= mask
        # Existing wire regions are absorbing boundaries, not missing ink to fill.
        _, branch_labels = cv2.connectedComponents((ink.astype(bool) & ~absorbing).astype(np.uint8),
                                                   connectivity=8)
        branch_seeds = set(np.unique(branch_labels[max(0, y - 1):y + 2, max(0, x - 1):x + 2])) - {0}
        if len(branch_seeds) != 1:
            report["frontier_state"] = "seed_at_target_or_ambiguous"
            return report
        branch = branch_labels == next(iter(branch_seeds))
        touches = bool(branch[0].any() or branch[-1].any() or
                       branch[:, 0].any() or branch[:, -1].any())
        # This computes 8-neighbor adjacency only; the original ink is unchanged.
        adjacent = cv2.dilate(branch.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        first_targets = sorted(name for name, mask in target_masks.items()
                               if (adjacent & mask & ink.astype(bool)).any())
        bounded = not touches and first_targets == report["targets"]
        report.update({"precontact_pixels": int(branch.sum()), "precontact_touches_boundary": touches,
                       "first_contact_targets": first_targets, "bounded_first_contact": bounded,
                       "frontier_state": "bounded_first_contact" if bounded else "unresolved_precontact_branch"})
        if bounded and include_path:
            target_ink = absorbing & ink.astype(bool)
            goal = target_cores[first_targets[0]] & ink.astype(bool)
            path = _first_contact_path(
                branch, target_ink, goal, (px - left, py - top), (left, top))
            report["contact_path_image"] = path
            if path:
                choices = [(project(path[-1], segment), index) for index, segment in
                           enumerate(targets[first_targets[0]])]
                (distance, _, nearest), index = min(choices, key=lambda item: (item[0][0], item[1]))
                if distance <= math.sqrt(.5) + 1e-7:
                    report["contact_path_target"] = {"target": first_targets[0], "segment": index,
                                                     "point": list(nearest),
                                                     "raster_distance": distance}
    return report
