"""Attach existing unowned IC pins using complete, bounded raw-ink routes."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .direct_contact_review import body_end
from .edarace_bridge import parse_hypergraph
from .local_contact_evidence import record_contact_evidence
from .partial_pin_review import lead_slots
from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .short_wire_review import colour_support, raw_colour_connected
from .wire import _runs, junction_dots


def recover_unowned_ic_incidence(output, rgb, origin, *, junctions=None):
    result = copy.deepcopy(output)
    report = {"attached": [], "rejected": {}}
    if junctions is None:
        report["rejected"] = {"missing_junction_snapshot": 1}
        return result, report
    owners = defaultdict(set)
    for nid, net in output["nets"].items():
        for ref in parse_hypergraph(net["hyperGraph"], output["components"]):
            owners[ref].add(nid)
    points = {cid + "." + key.removeprefix("pin_"):
              [p["point"]["x"], origin - p["point"]["y"]]
              for cid, group in output["pins"].items() for key, p in group.items()}
    boxes = {cid: [c["bbox"][0], origin - c["bbox"][3],
                   c["bbox"][2], origin - c["bbox"][1]] for cid, c in output["components"].items()}
    targets = {nid: [[[p["x"], origin - p["y"]] for p in edge] for edge in net["edges"].values()]
               for nid, net in output["nets"].items() if net["edges"] and
               parse_hypergraph(net["hyperGraph"], output["components"])}
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25)).astype(np.uint8)
    ink = ((np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2] + 25) &
           (pixels.max(axis=2) - pixels.min(axis=2) > 25))
    labels, disks = raw_junction_disks(red)
    nodes = [{**j, "point": list(j["point"]) if isinstance(j["point"], (list, tuple)) else
              [j["point"]["x"], j["point"]["y"]]} for j in junctions]
    barriers = [j["point"] for j in nodes if j.get("connected") is False]
    crossings = junction_dots(green, _runs(green, True, 7, 5), _runs(green, False, 7, 5))
    barriers.extend(j["point"] for j in crossings if j["connected"] is False and
                    not any(n.get("connected") is True and math.dist(n["point"], j["point"]) <= 2
                            for n in nodes))
    rejected = Counter()
    for cid, group in output["pins"].items():
        if output["components"][cid]["type"] != "box":
            continue
        slots = lead_slots({"bbox": boxes[cid]}, red)
        complete = lead_slots({"bbox": boxes[cid]}, red, require_complete=True)
        claims = Counter(i for key in group for i, slot in enumerate(slots)
                         if math.dist(points[cid + "." + key.removeprefix("pin_")], slot["point"]) <= 3)
        for key, pin in group.items():
            ref = cid + "." + key.removeprefix("pin_")
            if owners[ref]:
                continue
            name = str(pin.get("pinname", "")).upper().replace(" ", "")
            if not name or name in {"NC", "N/C", "DNC", "NO_CONNECT"}:
                rejected["unknown_or_no_connect"] += 1
                continue
            point = points[ref]
            choices = [i for i, slot in enumerate(slots) if math.dist(point, slot["point"]) <= 3]
            if len(choices) != 1 or claims[choices[0]] != 1 or slots[choices[0]] not in complete:
                rejected["unproven_unique_complete_lead"] += 1
                continue
            face = body_end(point, boxes[cid])
            if face is None:
                rejected["no_body_face"] += 1
                continue
            support = colour_support(red, green, (face, point))
            if (support["red_support"] is None or support["red_support"] < .5 or
                    not raw_colour_connected(ink, np.zeros_like(ink), (face, point))):
                rejected["unproven_body_to_terminal"] += 1
                continue
            record = record_contact_evidence(rgb, point, targets, radius=128,
                context={"purpose": "unowned_existing_ic_identity", "source_ref": ref,
                         "components": output["components"], "pins": output["pins"], "nets": output["nets"]},
                blocked_boxes=list(boxes.values()), disconnect_points=barriers)
            evidence = record["evidence"]
            path = evidence.get("contact_path_image", [])
            target = evidence.get("contact_path_target")
            if not evidence.get("bounded_first_contact") or not path or not target:
                rejected[evidence.get("frontier_state", evidence["state"])] += 1
                continue
            if math.dist(path[0], point) > math.sqrt(.5) + 1e-7:
                rejected["seed_offset"] += 1
                continue
            if any(other != ref and any(math.dist(p, q) <= 2 for q in path)
                   for other, p in points.items()):
                rejected["competing_pin_on_path"] += 1
                continue
            valid = True
            for x, y in path:
                if green[y, x] or (red[y, x] and math.dist((x, y), point) <= 2):
                    continue
                nearby = set(np.unique(labels[max(0, y - 1):y + 2, max(0, x - 1):x + 2])) & disks.keys()
                # Quantized disk rims must already be coloured ink; white gaps never qualify.
                if not ink[y, x] or len(nearby) != 1:
                    valid = False
                    break
            if not valid:
                rejected["path_not_wire_or_validated_disk"] += 1
                continue
            nid = target["target"]
            members = parse_hypergraph(result["nets"][nid]["hyperGraph"], output["components"])
            result["nets"][nid]["hyperGraph"] = "(" + ",".join([*members, ref]) + ")"
            report["attached"].append({"pin": ref, "target_net": nid, "record": record})
    report["rejected"] = dict(rejected)
    return result, report
