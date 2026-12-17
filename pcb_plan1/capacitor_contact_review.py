"""Image-evidenced membership repair for isolated existing capacitor terminals."""
import copy
import math
from collections import Counter, defaultdict

from .capacitor_geometry import find_capacitor_plates
from .edarace_bridge import parse_hypergraph, split_ref
from .local_contact_evidence import local_contact_evidence
from .power import _red_mask
from .symbol_ownership import enclosure_evidence
from .visible_ic_pins import _horizontal_leads
from .topology import project, segment_hits


def recover_capacitor_contacts(output, rgb, y_origin, *, junctions=None, partial_owned_contact=False):
    if not isinstance(partial_owned_contact, bool):
        raise ValueError('Partial capacitor contact mode must be boolean')
    result = copy.deepcopy(output)
    if junctions is None:
        return result, {"joins": [], "nets_joined": 0, "skipped": {"missing_junction_evidence": 1}}
    components = output["components"]
    members = {nid: parse_hypergraph(net.get("hyperGraph"), components)
               for nid, net in output["nets"].items()}
    owners = defaultdict(set)
    for nid, refs in members.items():
        for ref in refs:
            owners[ref].add(nid)
    boxes = {cid: [c["bbox"][0], y_origin - c["bbox"][3],
                   c["bbox"][2], y_origin - c["bbox"][1]] for cid, c in components.items()}
    points = {cid + "." + number.removeprefix("pin_"):
              (pin["point"]["x"], y_origin - pin["point"]["y"])
              for cid, group in output["pins"].items() for number, pin in group.items()}
    targets = {nid: [[(p["x"], y_origin - p["y"]) for p in edge] for edge in net["edges"].values()]
               for nid, net in output["nets"].items() if net.get("edges") and members[nid]}
    barriers = [(j["point"]["x"], j["point"]["y"]) if isinstance(j["point"], dict) else j["point"]
                for j in junctions if j["connected"] is False]
    plates, red = find_capacitor_plates(rgb), _red_mask(rgb)
    proposed, reasons = [], Counter()
    for source, refs in members.items():
        if len(refs) != 1 or output["nets"][source].get("edges") != {}:
            continue
        ref = refs[0]
        resolved = split_ref(ref, components)
        if resolved is None or len(owners[ref]) != 1 or ref not in points:
            continue
        cid, _ = resolved
        if components[cid].get("type") != "c" or len(output["pins"].get(cid, {})) != 2:
            continue
        a, b, c, d = boxes[cid]
        choices = [plate for plate in plates if math.dist(plate["centre"], ((a + c) / 2, (b + d) / 2)) <= 10]
        if len(choices) != 1:
            reasons["no_unique_plate_pair"] += 1
            continue
        plate = choices[0]
        if enclosure_evidence(rgb, plate["bbox"]):
            reasons["unresolved_symbol_ownership"] += 1
            continue
        a, b, c, d = plate["bbox"]
        vertical = plate["orientation"] == "v"
        box = [b, a, d, c] if vertical else [a, b, c, d]
        mask = red.T if vertical else red
        ends = [_horizontal_leads(mask, box, side, require_complete=partial_owned_contact) for side in ("left", "right")]
        if any(len(side) != 1 for side in ends):
            reasons["no_unique_visible_leads"] += 1
            continue
        if abs(ends[0][0][1] - ends[1][0][1]) > 2:
            reasons["unaligned_visible_leads"] += 1
            continue
        tips = [[y, x] if vertical else [x, y] for side in ends for x, y in side]
        pin_points = [points[cid + "." + n.removeprefix("pin_")] for n in output["pins"][cid]]
        matches = [[i for i, tip in enumerate(tips) if math.dist(p, tip) <= 3] for p in pin_points]
        pin_proof = None
        if partial_owned_contact:
            from .direct_contact_review import red_lead_to_body
            keys = list(output['pins'][cid])
            selected = keys.index('pin_'+ref.removeprefix(cid+'.'))
            if len(matches[selected]) != 1:
                reasons['source_not_at_visible_contact'] += 1
                continue
            selected_side = matches[selected][0]
            faces = [[tips[0][0], b], [tips[1][0], d]] if vertical else [[a, tips[0][1]], [c, tips[1][1]]]
            lead_segments = [[face, tip] for face, tip in zip(faces, tips)]
            sides = [[i for i, lead in enumerate(lead_segments) if project(p, lead)[0] <= 3]
                     for p in pin_points]
            if (any(len(values) != 1 for values in sides) or sides[0] == sides[1]
                    or sides[selected][0] != selected_side
                    or any(not red_lead_to_body(red, p, plate['bbox']) for p in pin_points)):
                reasons['other_pin_not_on_opposite_owned_lead'] += 1
                continue
            if any(other != cid and min(c, ob[2]) > max(a, ob[0]) and min(d, ob[3]) > max(b, ob[1]) for other, ob in boxes.items()):
                reasons['competing_plate_owner'] += 1
                continue
            selected_lead = lead_segments[selected_side]
            all_nodes = [(j['point']['x'], j['point']['y']) if isinstance(j['point'], dict) else j['point'] for j in junctions]
            if (any(project(p, selected_lead)[0] <= 2 for p in all_nodes)
                    or any(other != ref and project(p, selected_lead)[0] <= 2 for other, p in points.items())
                    or any(any(math.dist(hit, tips[selected_side]) > 3 for hit in segment_hits(selected_lead, edge))
                           or any(project(p, selected_lead)[0] <= 2 and math.dist(p, tips[selected_side]) > 3 for p in edge)
                           for group in targets.values() for edge in group)):
                reasons['protected_source_lead'] += 1
                continue
            pin_proof = dict(source_side=selected_side, tips=tips, lead_segments=lead_segments,
                             pin_sides=[values[0] for values in sides], other_pin_moved=False)
        elif any(len(m) != 1 for m in matches) or matches[0] == matches[1]:
            reasons["pins_do_not_match_visible_leads"] += 1
            continue
        point = points[ref]
        if any(other != ref and math.dist(point, p) <= 2 for other, p in points.items()):
            reasons["competing_pin"] += 1
            continue
        evidence = local_contact_evidence(rgb, point, targets, blocked_boxes=list(boxes.values()),
                                          disconnect_points=barriers, stop_at_targets=True)
        if not evidence.get("bounded_first_contact", False):
            reasons[evidence.get("frontier_state", evidence["state"])] += 1
            continue
        target = evidence["first_contact_targets"][0]
        proposal = {"source_net": source, "target_net": target, "pin": ref,
                    "point": list(point), "evidence": evidence}
        if pin_proof is not None:
            proposal['pin_evidence'] = pin_proof
        proposed.append(proposal)
    if partial_owned_contact and len(proposed) > 8:
        return result, {'joins': [], 'nets_joined': 0, 'skipped': {'partial_contact_budget_exceeded': len(proposed)}}
    for proposal in proposed:
        target = result["nets"][proposal["target_net"]]
        refs = parse_hypergraph(target["hyperGraph"], components)
        target["hyperGraph"] = "(" + ",".join([*refs, proposal["pin"]]) + ")"
        del result["nets"][proposal["source_net"]]
    return result, {"joins": proposed, "nets_joined": len(proposed), "skipped": dict(reasons)}
