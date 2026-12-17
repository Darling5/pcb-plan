"""Joint full-view text, T-body ownership and raw wire contact recovery."""
import copy
import hashlib
import math

import numpy as np

from .power import voltage_body_candidates, fit_voltage_symbol_body, voltage_body_contact
from .topology import project
from .voltage_recovery import _transform_bounds, _overlaps
from .edarace_bridge import parse_hypergraph


def recover_named_power(output, rgb, origin, evidence, *, junctions=None, max_new=4):
    result = copy.deepcopy(output)
    report = {"added": [], "rejected": []}
    if not isinstance(max_new, int) or isinstance(max_new, bool) or not 0 <= max_new <= 4:
        raise ValueError("Named power budget must be an integer in [0,4]")
    if (not isinstance(evidence, dict) or junctions is None or
            evidence.get("image_shape") != list(rgb.shape) or
            evidence.get("image_sha256") != hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()):
        report["rejected"].append({"reason": "missing_or_stale_rotation_evidence"})
        return result, report
    floor = evidence.get("native_min_score")
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not math.isfinite(floor) or not .45 <= floor <= 1:
        report["rejected"].append({"reason": "unsupported_native_confidence_floor"})
        return result, report
    h, w = rgb.shape[:2]

    def eligible(row):
        if not isinstance(row, dict) or row.get("text") not in {"VCC", "VDD"}:
            return False
        score, box = row.get("score"), row.get("bbox")
        if (not isinstance(score, (int, float)) or isinstance(score, bool) or
                not math.isfinite(score) or not floor <= score <= 1 or
                not isinstance(box, (list, tuple)) or len(box) != 4):
            return False
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in box):
            return False
        return 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h and box[3] - box[1] >= 1.2 * (box[2] - box[0])

    views = evidence.get("views", {})
    if not isinstance(views, dict) or any(not isinstance(views.get(key), list) for key in ("1", "3")):
        report["rejected"].append({"reason": "malformed_rotation_views"})
        return result, report
    first = [r for r in views.get("1", []) if eligible(r)]
    second = [r for r in views.get("3", []) if eligible(r)]
    same = lambda a, b: a["text"] == b["text"] and max(abs(x-y) for x, y in zip(a["bbox"], b["bbox"])) <= 3
    boxes = {cid: [c["bbox"][0], origin - c["bbox"][3], c["bbox"][2], origin - c["bbox"][1]]
             for cid, c in output["components"].items()}
    blocked = [box for cid, box in boxes.items() if output["components"][cid]["type"] not in {"v", "gnd"}]
    powers = [box for cid, box in boxes.items() if output["components"][cid]["type"] in {"v", "gnd"}]
    wires = {nid: [[[p["x"], origin - p["y"]] for p in edge] for edge in n["edges"].values()]
             for nid, n in output["nets"].items() if n["edges"] and n["hyperGraph"] not in {"", "()"}}
    points = [[p["point"]["x"], origin - p["point"]["y"]] for g in output["pins"].values() for p in g.values()]
    barriers = [j["point"] if isinstance(j["point"], (list, tuple)) else [j["point"]["x"], j["point"]["y"]]
                for j in junctions if j.get("connected") is False]
    bodies = voltage_body_candidates(rgb)
    plans = []
    for a in first:
        matches = [b for b in second if same(a, b)]
        if len(matches) != 1 or sum(same(other, matches[0]) for other in first) != 1:
            continue
        b = matches[0]
        text_box = [(x+y)/2 for x, y in zip(a["bbox"], b["bbox"])]
        cx, cy = (text_box[0]+text_box[2])/2, (text_box[1]+text_box[3])/2
        if any(box[0] <= cx <= box[2] and box[1] <= cy <= box[3] for box in boxes.values()):
            continue
        choices = []
        for body in bodies:
            if any(_overlaps(body["bbox"], box) for box in powers):
                continue
            if fit_voltage_symbol_body(rgb, body["bbox"], blocked_boxes=blocked, candidates=bodies) is None:
                continue
            left, top, right, bottom = _transform_bounds(body["bbox"], w, h, body["rotation"])
            ta, tb, tc, td = _transform_bounds(text_box, w, h, body["rotation"])
            span = max(right-left, bottom-top)
            if not (top-2*span <= tb < td <= top+1 and left-span <= (ta+tc)/2 <= right+span):
                continue
            contact = voltage_body_contact(rgb, body, [s for group in wires.values() for s in group])
            targets = [nid for nid, lines in wires.items() if contact and
                       any(project(contact["point"], line)[0] <= 2 for line in lines)]
            if (contact is None or len(targets) != 1 or
                    any(math.dist(contact["point"], point) <= 2 for point in [*points, *barriers])):
                continue
            choices.append({"body": body, "contact": contact, "target_net": targets[0],
                            "label": a["text"], "text_bbox": text_box, "readings": [a, b]})
        if len(choices) == 1:
            plans.append(choices[0])
    if len(plans) > max_new:
        report["rejected"].append({"reason": "named_power_budget_exceeded"})
        return result, report
    counts = {}
    for plan in plans:
        key = tuple(plan["body"]["bbox"])
        counts[key] = counts.get(key, 0) + 1
    for plan in plans:
        if counts[tuple(plan["body"]["bbox"])] != 1:
            report["rejected"].append({"reason": "competing_text_owners"})
            continue
        index = 10001
        while "∅" + str(index) in result["components"]:
            index += 1
        cid = "∅" + str(index)
        a, b, c, d = plan["body"]["bbox"]
        x, y = plan["contact"]["point"]
        result["components"][cid] = {"Name": cid, "name": cid, "type": "v", "value": plan["label"],
                                      "bbox": [a, origin-d, c, origin-b]}
        result["pins"][cid] = {"pin_1": {"pinname": "Pin1", "point": {"x": x, "y": origin-y}}}
        net = result["nets"][plan["target_net"]]
        members = parse_hypergraph(net["hyperGraph"], result["components"])
        net["hyperGraph"] = "(" + ",".join([*members, cid + ".1"]) + ")"
        report["added"].append({"component": cid, **plan})
    return result, report
