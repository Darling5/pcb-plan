"""Recover unowned numbered box terminals at uniquely supported wire ends."""
import copy
import math
import re
from collections import Counter

from .edarace_bridge import parse_hypergraph
from .partial_pin_review import lead_slots, same_slot
from .power import _red_mask
from .source_terminal_glyphs import terminal_glyph_views, terminal_name_views
from .topology import project

_NUMBER = re.compile(r"[1-9][0-9]{0,2}")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_./+#-]{0,23}")


def recover_missing_box_wire_terminals(output, rgb, origin, recognize, *, box_origin=None):
    def raster(p):
        return [p["x"], origin - p["y"]]

    box_origin = origin if box_origin is None else box_origin
    all_pins = [raster(p["point"]) for pins in output["pins"].values() for p in pins.values()]
    edges = [(key, [raster(p) for p in edge])
             for key, net in output["nets"].items() for edge in net["edges"].values()]
    red = _red_mask(rgb)
    candidates = []
    for ref, component in output["components"].items():
        known = output["pins"].get(ref, {})
        if component["type"] != "box" or len(known) < 2:
            continue
        x1, y1, x2, y2 = component["bbox"]
        box = [x1, box_origin-y2, x2, box_origin-y1]
        slots = lead_slots({"bbox": box}, red, require_complete=True)
        known_points = [raster(p["point"]) for p in known.values()]
        if sum(any(math.dist(slot["point"], p) <= 3 for p in known_points) for slot in slots) < 2:
            continue
        for slot in slots:
            side = slot["side"]
            x, y = point = slot["point"]
            if side not in ("left", "right") or any(same_slot(point, p, box, 4) for p in known_points):
                continue
            if any(math.dist(point, p) <= 3 for p in all_pins):
                continue
            near = [(key, line) for key, line in edges if project(point, line)[0] <= 2]
            if len(near) != 1:
                continue
            key, line = near[0]
            dx = -1 if side == "left" else 1
            endpoint, far = sorted(line, key=lambda p: dx*p[0])
            if math.dist(endpoint, point) > 2 or dx*(far[0]-x) < 5 or abs(far[1]-y) > 2:
                continue
            # The lead must touch green ink beyond its measured red tip.
            xx, yy = round(x), round(y)
            if not (1 <= yy < rgb.shape[0]-1 and 5 <= xx < rgb.shape[1]-5):
                continue
            pixels = rgb[yy-1:yy+2, [xx+dx*i for i in range(1, 5)]].astype("int16")
            green = (pixels[:,:,1] > pixels[:,:,0]+25) & (pixels[:,:,1] > pixels[:,:,2]+25)
            if not green.any(axis=0).all():
                continue
            number = terminal_glyph_views(rgb, box, slot, slots)
            name = terminal_name_views(rgb, box, slot, slots)
            if not number or not name:
                continue
            left, _, right, _ = name[1]["glyph_bounds"]
            if (side == "left" and right >= (x1+x2)/2 or
                    side == "right" and left <= (x1+x2)/2):
                continue
            members = parse_hypergraph(output["nets"][key]["hyperGraph"], output["components"])
            if members:
                candidates.append((ref, key, endpoint, members, number[0]+name[0]))
    if not candidates or len(candidates) > 64:
        return output, []
    readings = recognize([view for row in candidates for view in row[-1]])
    if len(readings) != 4 * len(candidates):
        return output, []
    plans = []
    for i, (ref, key, endpoint, members, _) in enumerate(candidates):
        a, b, c, d = readings[4*i:4*i+4]
        number, name = a["text"], c["text"]
        if (number != b["text"] or min(a["score"], b["score"]) < .99 or
                not _NUMBER.fullmatch(number) or "pin_"+number in output["pins"][ref]):
            continue
        # The weaker rendering can lose antialiased strokes. Require exact
        # agreement plus a stronger reading, in addition to the two number reads.
        if (name != d["text"] or max(c["score"], d["score"]) < .87 or
                min(c["score"], d["score"]) < .75 or not _NAME.fullmatch(name)):
            continue
        types = {output["components"][p.rsplit(".", 1)[0]]["type"] for p in members}
        if ("gnd" in types and (name.upper() not in {"GND", "VSS"} or "v" in types)
                or "v" in types and name.upper() not in {"VCC", "VDD", "V3", "VIN", "VBAT"}):
            continue
        plans.append((ref, number, name, key, endpoint))
    if not plans:
        return output, []
    identities = Counter((ref, number) for ref, number, *_ in plans)
    contacts = Counter(tuple(endpoint) for *_, endpoint in plans)
    result = copy.deepcopy(output)
    changes = []
    for ref, number, name, key, endpoint in plans:
        if identities[ref, number] != 1 or contacts[tuple(endpoint)] != 1:
            continue
        result["pins"][ref]["pin_"+number] = {"pinname": name,
            "point": {"x": endpoint[0], "y": origin-endpoint[1]}}
        net = result["nets"][key]
        members = parse_hypergraph(net["hyperGraph"], result["components"])
        net["hyperGraph"] = "(" + ",".join([*members, ref+"."+number]) + ")"
        changes.append({"component": ref, "number": number, "name": name, "net": key})
    return result, changes
