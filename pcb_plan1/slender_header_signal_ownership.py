"""Find independently observed same-name labels on a header lead and a net."""
import copy
import math
from collections import Counter
from itertools import combinations

import numpy as np
import cv2

from .green_wire_layer import green_wire_mask
from .edarace_bridge import parse_hypergraph
from .topology import project, segment_hits
from .traced_wire_labels import canonical_gpio_label, gpio_numeric_label_candidate


def _page_gpio_label(word):
    return canonical_gpio_label(word["text"]) if word["score"] >= .9 else None


def _is_page_gpio_word(word):
    return word["score"] >= .9 and word["text"].startswith(("GPIO", "GPI0"))


def _reread_peer_label(rgb, box, recognize):
    left, top, right, bottom = map(round, box)
    patch = rgb[max(0, top):bottom, max(0, left):right].astype(np.int16)
    if not patch.size or max(patch.shape[:2]) > 512:
        return None
    low, high = patch.min(axis=2), patch.max(axis=2)
    views = []
    for cutoff in (185, 210, 235, 248):
        neutral = (high - low <= 25) & (high < cutoff)
        ys, xs = np.where(neutral)
        if not len(xs):
            continue
        ink = np.where(neutral[..., None], patch, 255).astype(np.uint8)
        ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        padded = cv2.copyMakeBorder(ink, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                    value=(255, 255, 255))
        views.extend(cv2.resize(padded, None, fx=scale, fy=scale, interpolation=mode)
                     for scale in (4, 3) for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST))
    readings = recognize(views) if views else []
    if len(readings) != len(views):
        return None
    labels = [(canonical_gpio_label(row["text"]), row["score"]) for row in readings]
    credible = {label for label, score in labels if label and score >= .9}
    if len(credible) != 1:
        return None
    label = next(iter(credible))
    if gpio_numeric_label_candidate([readings[i:i + 2] for i in range(0, len(readings), 4)]) == label:
        return label
    # Require paired agreement at two distinct thresholds and one strong read.
    confirmed = sum(any(all(value == label and score >= .93 for value, score in labels[j:j + 2])
                        for j in (i, i + 2)) for i in range(0, len(labels), 4))
    if confirmed >= 2 and any(value == label and score >= .95 for value, score in labels):
        return label
    return None


def read_header_signal_candidates(rgb, headers, traces, texts, read):
    """Re-read only straight leads with a nearby full-page GPIO observation."""
    pitches = {}
    for header in headers:
        if header["side"] not in {"left", "right"}:
            continue
        rows = sorted(p["point"][1] for p in header["pins"])
        if len(rows) >= 3:
            pitches[header["designator"]] = float(np.median(np.diff(rows)))
    words = [text for text in texts if _is_page_gpio_word(text)]
    candidates = {}
    for trace in traces:
        pitch = pitches.get(trace["component"], 0)
        if not 8 <= pitch <= 64 or trace["overlay_pixels"]:
            continue
        segment = trace["segment"]
        if sum(_owns_label(rgb, word["bbox"], segment) for word in words) != 1:
            continue
        (x0, y), (x1, _) = segment
        left, right = sorted((round(x0), round(x1)))
        if not 48 <= right - left <= 1024:
            continue
        row = round(y)
        patch = rgb[max(0, row - round(.85 * pitch)):row + 1,
                    max(0, left + 5):right + 2].astype(np.int16)
        if not patch.size:
            continue
        low, high = patch.min(axis=2), patch.max(axis=2)
        views = []
        for cutoff in (200, 225, 240):
            neutral = (high - low <= 25) & (high < cutoff)
            ink = np.where(neutral[:, :, None], patch, 255).astype(np.uint8)
            padded = cv2.copyMakeBorder(ink, 4, 4, 4, 4, cv2.BORDER_CONSTANT,
                                        value=(255, 255, 255))
            view = cv2.resize(padded, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
            thin = cv2.dilate(view, np.ones((2, 2), np.uint8))
            views.extend((view, thin))
        readings = []
        for view in views:
            found = read(view)
            readings.append(found[0] if len(found) == 1 else {})
        candidate = gpio_numeric_label_candidate([readings[i:i + 2] for i in (0, 2, 4)])
        if candidate:
            candidates[trace["component"], trace["pin"]] = candidate
    return candidates


def _owns_label(rgb, box, segment):
    left, top, right, bottom = box
    (x0, y0), (x1, y1) = segment
    if right - left < 8 or bottom <= top or abs(y0 - y1) > 1:
        return False
    y = (y0 + y1) / 2
    # Detector boxes include descender padding around the visible wire.
    if abs(y - bottom) > 6:
        return False
    start = max(0, math.ceil(max(left, min(x0, x1))))
    stop = min(rgb.shape[1], math.floor(min(right, max(x0, x1))) + 1)
    if stop - start < .8 * (right - left):
        return False
    row = round(y)
    if not 1 <= row < rgb.shape[0] - 1:
        return False
    green, _ = green_wire_mask(rgb[row - 1:row + 2, start:stop])
    return np.any(green, axis=0).mean() >= .9


def _single_terminal_branch(output, net_id, rgb, origin):
    net = output["nets"][net_id]
    members = parse_hypergraph(net["hyperGraph"])
    if len(members) != 1 or len(net["edges"]) not in (1, 2):
        return False
    if len(net["edges"]) == 1:
        return True
    ref, pin = members[0].rsplit(".", 1)
    contact = output["pins"].get(ref, {}).get("pin_" + pin)
    if contact is None:
        return False
    segments = [[(p["x"], origin - p["y"]) for p in edge]
                for edge in net["edges"].values()]
    endpoints = Counter(point for segment in segments for point in segment)
    ends = [point for point, count in endpoints.items() if count == 1]
    anchor = contact["point"]["x"], origin - contact["point"]["y"]
    if len(endpoints) != 3 or len(ends) != 2 or anchor not in ends:
        return False
    axes = []
    for (x1, y1), (x2, y2) in segments:
        a, b = sorted(map(round, (x1, x2)))
        c, d = sorted(map(round, (y1, y2)))
        if not (1 <= a <= b < rgb.shape[1] - 1 and 1 <= c <= d < rgb.shape[0] - 1):
            return False
        if c == d and b - a >= 3:
            patch, axis = rgb[c - 1:c + 2, a:b + 1], 0
        elif a == b and d - c >= 3:
            patch, axis = rgb[c:d + 1, a - 1:a + 2], 1
        else:
            return False
        green, _ = green_wire_mask(patch)
        covered = np.any(green, axis=axis)
        # The pin pixel itself can belong to the red symbol lead.
        if anchor in ((x1, y1), (x2, y2)):
            covered = covered[1:] if anchor[axis] == (a if axis == 0 else c) else covered[:-1]
        if not covered.all():
            return False
        axes.append(axis)
    return axes[0] != axes[1]


def observe_header_signal_peers(output, rgb, traces, candidates, texts, origin, *, recognize=None):
    """Return ownership evidence without modifying the output netlist.

    Candidates come from OCR of the trace-local crop, and texts come from
    full-page OCR. Only an exact literal supported by both passes can qualify.
    """
    edges = [
        (net_id, edge_id, [(p["x"], origin - p["y"]) for p in edge])
        for net_id, net in output["nets"].items()
        for edge_id, edge in net["edges"].items()
    ]
    evidence = []
    for trace in traces:
        terminal = (trace["component"], trace["pin"])
        label = candidates.get(terminal)
        if not label or trace["overlay_pixels"]:
            continue
        readings = [text for text in texts if _page_gpio_label(text) == label]
        source = [text for text in readings if _owns_label(rgb, text["bbox"], trace["segment"])]
        if len(source) != 1:
            continue
        source_box = source[0]["bbox"]
        if any(other is not trace and _owns_label(rgb, source_box, other["segment"])
               for other in traces):
            continue
        if any(_owns_label(rgb, source_box, segment) for _, _, segment in edges):
            continue
        peers = []
        for text in readings:
            box = text["bbox"]
            separation = max(box[0] - source_box[2], source_box[0] - box[2],
                             box[1] - source_box[3], source_box[1] - box[3])
            if separation < 10:
                continue
            owners = [(net, edge, segment) for net, edge, segment in edges
                      if _owns_label(rgb, box, segment)]
            if owners:
                peers.append((text, owners))
        if not peers or len(peers) > 3 or any(len(owners) != 1 or text["score"] < .95
                                             for text, owners in peers):
            continue
        peer_nets = [owners[0][0] for _, owners in peers]
        if len(peers) > 1:
            if recognize is None or len(set(peer_nets)) != len(peers):
                continue
            if any(not _single_terminal_branch(output, nid, rgb, origin) for nid in peer_nets):
                continue
            if any(_reread_peer_label(rgb, text["bbox"], recognize) != label
                   for text, _ in peers):
                continue
        peer, [(net, edge, segment)] = peers[0]
        if any(_is_page_gpio_word(text) and _page_gpio_label(text) != label
               and _owns_label(rgb, text["bbox"], owners[0][2])
               for _, owners in peers for text in texts):
            continue
        evidence.append({"component": terminal[0], "pin": terminal[1], "label": label,
                         "source": source[0], "peer": peer, "net": net, "edge": edge,
                         "merge_nets": peer_nets[1:]})
    return evidence


def append_header_signal_leads(output, rgb, traces, candidates, texts, origin, *, recognize=None):
    """Append disjoint observed leads to uniquely identified same-name nets."""
    evidence = observe_header_signal_peers(output, rgb, traces, candidates, texts, origin,
                                           recognize=recognize)
    if not evidence:
        return output, []
    segments = {(r["component"], r["pin"]): r["segment"] for r in traces}
    members = {nid: parse_hypergraph(net["hyperGraph"], output["components"])
               for nid, net in output["nets"].items()}
    assigned = {term for group in members.values() for term in group}
    pins = {(ref, pin): (p["point"]["x"], origin - p["point"]["y"])
            for ref, group in output["pins"].items() for pin, p in group.items()}
    edges = [[(p["x"], origin - p["y"]) for p in edge]
             for net in output["nets"].values() for edge in net["edges"].values()]
    claims = Counter((r["component"], r["pin"]) for r in evidence)
    plans = []
    for row in evidence:
        ref, number = row["component"], row["pin"]
        key = (ref, "pin_" + number)
        terminal = ref + "." + number
        start, end = segments[ref, number]
        if claims[ref, number] != 1 or key not in pins or terminal in assigned:
            continue
        if math.dist(start, pins[key]) > 1:
            continue
        segment = [pins[key], end]
        if any(project(point, segment)[0] <= 2 for other, point in pins.items() if other != key):
            continue
        if any(segment_hits(segment, edge) for edge in edges):
            continue
        plans.append((row, terminal, segment))
    conflicts = set()
    for (i, (left, _, a)), (j, (right, _, b)) in combinations(enumerate(plans), 2):
        overlapping_merge = (left["merge_nets"] or right["merge_nets"]) and (
            {left["net"], *left["merge_nets"]} & {right["net"], *right["merge_nets"]})
        if overlapping_merge or segment_hits(a, b):
            conflicts.update((i, j))
    result = copy.deepcopy(output)
    changes = []
    for i, (row, terminal, segment) in enumerate(plans):
        if i in conflicts:
            continue
        nid = row["net"]
        net = result["nets"][nid]
        edges = net["edges"]
        edge = next(f"edge_{n}" for n in range(1, len(edges) + 2) if f"edge_{n}" not in edges)
        edges[edge] = [{"x": x, "y": origin - y} for x, y in segment]
        members[nid].append(terminal)
        for peer_id in row["merge_nets"]:
            peer_net = result["nets"].pop(peer_id)
            for geometry in peer_net["edges"].values():
                peer_edge = next(f"edge_{n}" for n in range(1, len(edges) + 2)
                                 if f"edge_{n}" not in edges)
                edges[peer_edge] = geometry
            members[nid].extend(members[peer_id])
        net["hyperGraph"] = "(" + ",".join(members[nid]) + ")"
        changes.append({**row, "added_edge": edge})
    return (result, changes) if changes else (output, [])
