"""Withdraw stale membership at a visible NC marker; never remove terminals."""
import copy
import math
from collections import Counter

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph, split_ref
from .isolated_pin_review import no_connect_cross
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected


def withdraw_marked_members(output, rgb, y_origin):
    """Review wired multi-member nets with unique, body-owned cross contacts.

    This image-only review does not trust pin names such as NC, nor infer an
    alternative net. Singleton handling remains the existing pipeline's job.
    """
    result = copy.deepcopy(output)
    components = output["components"]
    members = {nid: parse_hypergraph(net["hyperGraph"], components)
               for nid, net in output["nets"].items()}
    counts = Counter(ref for group in members.values() for ref in group)
    points = {cid + "." + key.removeprefix("pin_"):
              (pin["point"]["x"], y_origin - pin["point"]["y"])
              for cid, group in output["pins"].items() for key, pin in group.items()}
    red = _red_mask(rgb)
    pixels = rgb.astype("int16")
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    coloured = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25) &
                (pixels.max(axis=2) - pixels.min(axis=2) > 25))
    blank = np.zeros_like(coloured)
    proposals = []
    for nid, refs in members.items():
        if len(refs) < 2 or not output["nets"][nid].get("edges"):
            continue
        for ref in refs:
            resolved = split_ref(ref, components)
            if resolved is None or counts[ref] != 1 or ref not in points:
                continue
            cid, _ = resolved
            if components[cid]["type"] != "box":
                continue
            point = points[ref]
            centre = no_connect_cross(rgb, point, reject_ambiguous=True)
            if centre is None or math.dist(centre, point) > 1.5:
                continue
            if any(other != ref and math.dist(p, centre) <= 5 for other, p in points.items()):
                continue
            a, b, c, d = components[cid]["bbox"]
            face = body_end(point, (a, y_origin - d, c, y_origin - b))
            if face is None:
                continue
            support = colour_support(red, green, (face, point))
            if (support["red_support"] is None or support["red_support"] < .5 or
                    not raw_colour_connected(coloured, blank, (face, point))):
                continue
            proposals.append({"net": nid, "pin": ref, "cross": list(centre),
                              "body_face": list(face), "support": support})
    # Do not leave an edge-bearing net without any reported terminal.
    removed = []
    for nid, refs in members.items():
        accepted = [row for row in proposals if row["net"] == nid]
        withdrawn = {row["pin"] for row in accepted}
        kept = [ref for ref in refs if ref not in withdrawn]
        if accepted and kept:
            result["nets"][nid]["hyperGraph"] = "(" + ",".join(kept) + ")"
            removed.extend(accepted)
    return result, {"withdrawn": removed}
