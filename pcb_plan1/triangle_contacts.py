"""Bounded, non-emitted contacts from observed connector pins to ground tips."""
import copy
import math
from collections import Counter

import numpy as np

from .edarace_bridge import parse_hypergraph
from .local_contact_evidence import contact_evidence_connectors, record_contact_evidence
from .topology import build_graph
from .wire import _runs, junction_dots


def _owners(output):
    return {ref: nid for nid, net in output["nets"].items()
            for ref in parse_hypergraph(net["hyperGraph"], output["components"])}


def _partition_preserved(before, after, movable):
    old, new = _owners(before), _owners(after)
    protected = set(old) - movable
    for owners, other in ((old, new), (new, old)):
        groups = {}
        for ref in protected:
            if ref not in other:
                return False
            groups.setdefault(owners[ref], set()).add(other[ref])
        if any(len(values) > 1 for values in groups.values()):
            return False
    return True


def add_triangle_contacts(perception, rgb, detections, ground_review, topology_settings, *,
                          measured_capacitor_sources=False):
    if type(measured_capacitor_sources) is not bool:
        raise ValueError('Measured capacitor contact mode must be boolean')
    result = copy.deepcopy(perception)
    report = {"accepted": [], "rejected": [], "warnings": []}
    if "junctions" not in perception:
        report["warnings"].append({"type": "triangle_contact_missing_junction_snapshot"})
        return result, report
    baseline, topo = build_graph(perception, **topology_settings)
    owners = _owners(baseline)
    targets = {}
    for update in ground_review["updates"]:
        cid = update["designator"]
        pin = perception["pins"].get(cid, {}).get("pin_1")
        point = update["evidence"]["contact"]
        if pin and [pin["point"]["x"], pin["point"]["y"]] == point:
            targets[cid] = [[point, point]]
    # Literal-label recovery has its own geometry stage; these symbols are not
    # included in refine_triangle_grounds' updates because they already own pins.
    def measured_literal_ground(device):
        anchor=device.get('text_anchor') or {}
        score=anchor.get('score',0)
        return (measured_capacitor_sources and anchor.get('text','').strip().upper()=='GND'
                and isinstance(score,(int,float)) and not isinstance(score,bool)
                and math.isfinite(score) and .9<=score<=1)
    literal=[d for d in detections if d.get('type')=='gnd' and
             (d.get('literal_triangle_evidence') or measured_literal_ground(d))]
    if literal:
        from .triangle_ground import triangle_ground_candidates
        measured=triangle_ground_candidates(rgb)
        for item in literal:
            cid=item['designator'];pin=perception['pins'].get(cid,{}).get('pin_1')
            if not pin:continue
            point=[pin['point']['x'],pin['point']['y']]
            box=(perception['components'].get(cid,{}).get('bbox')
                 if measured_capacitor_sources else item['bbox'])
            matches=[c for c in measured if c['contact']==point and c['bbox']==box]
            if len(matches)==1:targets[cid]=[[point,point]]
    report['verified_ground_targets']=len(targets)
    if not targets:
        return result, report
    barriers = [j["point"] for j in perception["junctions"] if j.get("connected") is False]
    barriers += [w["point"] for w in topo["warnings"] if w.get("type") == "unresolved_crossing"]
    p = rgb.astype("int16")
    green = ((p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)).astype("uint8")
    # Inspect short geometry without changing emitted-line length thresholds.
    short_crossings = junction_dots(green, _runs(green, True, 7, 5), _runs(green, False, 7, 5))
    for crossing in short_crossings:
        if crossing["connected"] is False and not any(
                j.get("connected") is True and math.dist(j["point"], crossing["point"]) <= 2
                for j in perception["junctions"]):
            barriers.append(crossing["point"])
    sources = [(d["designator"], str(pin["number"]), list(pin["point"]))
               for d in detections if d.get("open_connector_evidence") or
               (d.get('triangle_image_evidence') and d.get('triangle_library_evidence'))
               for pin in d["pins"]]
    measured_capacitors=set()
    nominal_sources={};measured_bodies={};source_evidence={}
    if measured_capacitor_sources:
        for device in detections:
            evidence=device.get('measured_passive_evidence') or {}
            model=device.get('observed_passive_contacts') or evidence.get('model') or {}
            if device.get('type')!='c' or model.get('kind')!='observed_capacitor_contacts':
                continue
            evidence_only=not device.get('observed_passive_contacts') and bool(evidence)
            if evidence_only and evidence.get('original_pins')!=device.get('pins',[]):
                continue
            source_pins=evidence.get('observed_pins',[]) if evidence_only else device.get('pins',[])
            for pin in source_pins:
                point=pin['point']
                if sum(math.dist(point,c)<.01 for c in model.get('contacts',[]))!=1:
                    continue
                ref=(device['designator'],str(pin['number']))
                measured_capacitors.add(ref)
                sources.append((*ref,list(point)))
                measured_bodies[ref]=model['body_bbox']
                source_evidence[ref]=model
                if evidence_only:
                    original=[p for p in device['pins'] if str(p['number'])==ref[1]]
                    if len(original)!=1:
                        nominal_sources[ref]=None
                    else:
                        nominal_sources[ref]=list(original[0]['point'])
    votes = Counter((cid, number) for cid, number, _ in sources)
    report['measured_capacitor_source_count']=len(measured_capacitors)
    additions, accepted = [], []
    for cid, number, expected in sources:
        ref = cid + "." + number
        pin = perception["pins"].get(cid, {}).get("pin_" + number)
        nid = owners.get(ref)
        if votes[cid, number] != 1 or not pin or nid is None:
            continue
        source_net = baseline["nets"][nid]
        if source_net["edges"] or parse_hypergraph(source_net["hyperGraph"], baseline["components"]) != [ref]:
            continue
        point = [pin["point"]["x"], pin["point"]["y"]]
        identity=(cid,number)
        original=nominal_sources.get(identity) if identity in nominal_sources else expected
        if original is None or math.dist(point,original)>(.01 if identity in nominal_sources else .5):
            report["rejected"].append({"pin": ref, "reason": "source_geometry_changed"})
            continue
        if identity in nominal_sources:
            point=list(expected)  # Only the path seed moves; the pin is unchanged.
        boxes = [c["bbox"] for key, c in perception["components"].items()
                 if key != cid and c["type"] not in ("gnd", "v")]
        if (cid,number) in measured_capacitors or any(d['designator']==cid and d.get('triangle_image_evidence') and
               d.get('triangle_library_evidence') for d in detections):
            # A triangular IC's connected red outline is not a conductor. Keep
            # its external measured lead, but do not trace through the body.
            boxes.append(measured_bodies.get(identity,perception['components'][cid]['bbox']))
        purpose=('measured_capacitor_to_observed_ground' if (cid,number) in measured_capacitors
                 else 'observed_connector_to_observed_ground')
        context = {"source_ref": ref, "source_pin": pin, "all_pins": perception["pins"],
                   "components": perception["components"], "junctions": perception["junctions"],
                   "ground_ownership": ground_review, "purpose": purpose}
        if identity in source_evidence:
            context['measured_source']=source_evidence[identity]
        inputs = {"context": context, "blocked_boxes": boxes, "disconnect_points": barriers}
        record = record_contact_evidence(rgb, point, targets, **inputs)
        if not record["evidence"].get("bounded_first_contact"):
            report["rejected"].append({"pin": ref, "reason": record["evidence"].get("frontier_state")})
            continue
        try:
            pieces = contact_evidence_connectors(record, rgb, point, targets, **inputs)
        except ValueError as error:
            report["rejected"].append({"pin": ref, "reason": str(error)})
            continue
        if identity in nominal_sources:
            from .topology import project
            reach=min(2.5,float(topology_settings.get('snap',15)))
            if min((project(original,piece)[0] for piece in pieces),default=math.inf)>reach:
                report['rejected'].append(dict(pin=ref,reason='nominal_pin_not_on_observed_route'))
                continue
        additions.extend(pieces)
        accepted.append({"pin": ref, "record": record, "pieces": len(pieces)})
    if not additions:
        return result, report
    result["connectors"].extend(additions)
    rebuilt, _ = build_graph(result, **topology_settings)
    rebuilt_owners=_owners(rebuilt)
    for row in accepted:
        target=row['record']['evidence'].get('contact_path_target',{}).get('target')
        if measured_capacitor_sources and (target is None or
                rebuilt_owners.get(row['pin'])!=rebuilt_owners.get(str(target)+'.1')):
            report['warnings'].append(dict(type='measured_contact_not_joined_after_rebuild',pin=row['pin']))
            return copy.deepcopy(perception),report
    movable = {row["pin"] for row in accepted}
    if not _partition_preserved(baseline, rebuilt, movable):
        report["warnings"].append({"type": "triangle_contact_collateral_partition_change"})
        return copy.deepcopy(perception), report
    report["accepted"] = accepted
    report["warnings"].append({"type": "triangle_contacts_applied", "pins": sorted(movable),
                               "non_emitted_segments": len(additions), "protected_partition_preserved": True})
    return result, report
