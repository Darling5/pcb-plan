"""Separate emitted green wire spans from red lead overhangs, without net edits."""
import copy
from collections import Counter
import math

import numpy as np

from .power import _red_mask
from .edarace_bridge import parse_hypergraph, split_ref
from .direct_contact_review import body_end
from .short_wire_review import colour_support, raw_colour_connected
from .partial_pin_review import lead_slots
from .raw_junction_disks import raw_junction_disks
from .topology import project, segment_hits


def colour_masks(rgb):
    p = rgb.astype(np.int16)
    red = _red_mask(rgb)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    labels, disks = raw_junction_disks(red)
    disk = np.isin(labels, list(disks))
    return red, green, disk


def emitted_span(segment, masks, *, minimum_length, allow_unsupported_tails=False):
    red, green, disk = masks
    a, b = segment
    horizontal = abs(a[1] - b[1]) <= 1
    vertical = abs(a[0] - b[0]) <= 1
    if horizontal == vertical:
        return None, "not_near_axis"
    count = math.ceil(math.dist(a, b)) + 1
    points = np.linspace(a, b, count)
    roles = []
    for px, py in points:
        x, y = round(px), round(py)
        if not 1 <= x < red.shape[1] - 1 or not 1 <= y < red.shape[0] - 1:
            return None, "image_boundary"
        sample = (slice(y - 1, y + 2), x) if horizontal else (y, slice(x - 1, x + 2))
        if green[sample].any() or disk[sample].any():
            roles.append("wire")
        elif red[sample].any():
            roles.append("lead")
        else:
            if not allow_unsupported_tails:
                return None, "unclassified_or_white_sample"
            roles.append("unknown")
    kept = [i for i, role in enumerate(roles) if role == "wire"]
    if not kept:
        return None, "no_wire"
    first, last = kept[0], kept[-1]
    if any(role != "wire" for role in roles[first:last + 1]):
        return None, "multiple_wire_intervals"
    if first == 0 and last == count - 1:
        return None, "already_wire_only"
    if 0 < first < 3 or 0 < count - 1 - last < 3:
        return None, "insufficient_lead_extent"
    result = [points[first].tolist(), points[last].tolist()]
    if math.dist(*result) < minimum_length:
        return None, "remaining_wire_too_short"
    return result, ("owned_boundary_required" if "unknown" in roles else "single_wire_interval")


def raster_slot_match(terminal, slot):
    if slot.get('side') not in {'left', 'right', 'top', 'bottom'}:
        return False
    axis = 0 if slot['side'] in {'left', 'right'} else 1
    return abs(terminal[axis]-slot['point'][axis]) <= 3 and abs(terminal[1-axis]-slot['point'][1-axis]) <= 1


def _owned_ic_boundary(output, nid, point, ink, origin, masks, *, raster_slots=False):
    red, green, _ = masks
    candidates = []
    for ref in parse_hypergraph(output["nets"][nid]["hyperGraph"], output["components"]):
        resolved = split_ref(ref, output["components"])
        if resolved is None:
            continue
        cid, number = resolved
        if output["components"][cid]["type"] != "box":
            continue
        pin = output["pins"].get(cid, {}).get("pin_" + number)
        if not pin or str(pin.get("pinname", "")).upper().replace(" ", "") in {"", "NC", "N/C", "DNC", "NO_CONNECT"}:
            continue
        terminal = [pin["point"]["x"], origin - pin["point"]["y"]]
        if math.dist(point, terminal) > 2:
            continue
        a, b, c, d = output["components"][cid]["bbox"]
        box = [a, origin - d, c, origin - b]
        slots = lead_slots({"bbox": box}, red, require_complete=True)
        def matches(terminal, slot):
            return math.dist(terminal, slot['point']) <= 3 or (raster_slots and raster_slot_match(terminal, slot))
        choices = [slot for slot in slots if matches(terminal, slot)]
        if len(choices) != 1 or sum(matches(
                [p["point"]["x"], origin - p["point"]["y"]], choices[0])
                for p in output["pins"][cid].values()) != 1:
            continue
        face = body_end(terminal, box)
        if face is None:
            continue
        support = colour_support(red, green, (face, terminal))
        if support["red_support"] is None or support["red_support"] < .5:
            continue
        if raw_colour_connected(ink, np.zeros_like(ink), (face, terminal)):
            candidates.append(ref)
    return candidates[0] if len(candidates) == 1 else None


def trim_colour_role_wires(output, rgb, origin, *, min_segment_length, owned_unsupported_tails=False, measured_ic_raster_slots=False):
    if not math.isfinite(min_segment_length) or min_segment_length <= 0:
        raise ValueError("Positive finite minimum segment length required")
    if not isinstance(measured_ic_raster_slots, bool):
        raise ValueError('Measured IC raster slots mode must be boolean')
    result = copy.deepcopy(output)
    masks = colour_masks(rgb)
    ink = None
    if owned_unsupported_tails:
        pixels = rgb.astype(np.int16)
        ink = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25) &
               (pixels.max(axis=2) - pixels.min(axis=2) > 25))
    edges = [(nid, eid, [[p["x"], origin - p["y"]] for p in edge])
             for nid, net in output["nets"].items() for eid, edge in net["edges"].items()]
    pins = [[p["point"]["x"], origin - p["point"]["y"]]
            for group in output["pins"].values() for p in group.values()]
    changes, rejected = [], Counter()
    for nid, eid, segment in edges:
        span, reason = emitted_span(segment, masks, minimum_length=min_segment_length,
                                    allow_unsupported_tails=owned_unsupported_tails)
        if span is None:
            rejected[reason] += 1
            continue
        boundary_owners = []
        if reason == "owned_boundary_required":
            boundary_owners = [_owned_ic_boundary(output, nid, new, ink, origin, masks,
                                                  raster_slots=measured_ic_raster_slots)
                               for old, new in zip(segment, span) if math.dist(old, new) > .5]
            if not boundary_owners or any(owner is None for owner in boundary_owners):
                rejected["unsupported_tail_without_owned_boundary"] += 1
                continue
        protected = False
        for old, new in zip(segment, span):
            if math.dist(old, new) <= .5:
                continue
            removed = [old, new]
            if any(project(p, removed)[0] <= 2 and math.dist(p, new) > 2 for p in pins):
                protected = True
                break
            for onid, oeid, other in edges:
                if (onid, oeid) == (nid, eid):
                    continue
                if (project(old, other)[0] <= 2 or
                        any(math.dist(p, new) > 2 for p in segment_hits(removed, other)) or
                        any(project(p, removed)[0] <= 2 and math.dist(p, new) > 2 for p in other)):
                    protected = True
                    break
            if protected:
                break
        if protected:
            rejected["protected_contact"] += 1
            continue
        result["nets"][nid]["edges"][eid] = [{"x": x, "y": origin - y} for x, y in span]
        change = {"net": nid, "edge": eid, "before": segment, "after": span}
        if boundary_owners:
            change["boundary_owners"] = boundary_owners
        changes.append(change)
    return result, {"changes": changes, "rejected": dict(rejected)}
