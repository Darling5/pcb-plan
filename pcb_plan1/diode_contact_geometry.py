"""Apply existing owned triangle/bar evidence to detected ordinary diodes."""
import copy
import math
import re
from collections import Counter

import numpy as np

from .led_geometry import plan_owned_led_contacts
from .power import _red_mask
from .wire_refinement import contact_colour_supported
from .topology import project


def plan_diode_contacts(rgb, detections, junctions):
    report = {"updates": [], "rejected": [], "preserved": []}
    if junctions is None:
        report["rejected"].append({"reason": "missing_junction_snapshot"})
        return report
    prepared = copy.deepcopy(detections)
    counts = Counter(d["designator"] for d in detections)
    eligible = {}
    for item in prepared:
        cid = item["designator"]
        anchor = item.get("text_anchor") or {}
        score = anchor.get("score", 0)
        original = {str(p["number"]): p for p in item.get("pins", [])}
        if (item["type"] != "d" or counts[cid] != 1 or not re.fullmatch(r"D\d+", cid)
                or anchor.get("text", "").strip() != cid
                or not isinstance(score, (int, float)) or isinstance(score, bool)
                or not math.isfinite(score) or score < .9
                or len(item.get("pins", [])) != 2 or set(original) != {"1", "2"}
                or original["1"]["name"] != "K" or original["2"]["name"] != "A"):
            continue
        a, b, c, d = item["bbox"]
        pad = 2 * max(c - a, d - b)
        item["image_cluster"] = {"bbox": [max(0, a - pad), max(0, b - pad),
            min(rgb.shape[1], c + pad), min(rgb.shape[0], d + pad)]}
        item["type"] = "led"
        eligible[cid] = next(x for x in detections if x["designator"] == cid)
    if not eligible:
        return report
    review = plan_owned_led_contacts(rgb, prepared, junctions, allow_hollow=True)
    report["rejected"] = [r for r in review["rejected"] if r.get("component") in eligible]
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25)
    origin = rgb.shape[0]
    for row in review["updates"]:
        cid = row["component"]
        if cid not in eligible:
            continue
        item, model = eligible[cid], row["evidence"]
        if row["connectors"]:
            report["rejected"].append({"component": cid, "reason": "nonzero_pin_connector_requires_stage_support"})
            continue
        if any(project(pin["point"], [model["pins"]["pin_" + str(pin["number"])]["body_point"],
                                      model["pins"]["pin_" + str(pin["number"])]["point"]])[0] > 3
               for pin in item["pins"]):
            report["rejected"].append({"component": cid, "reason": "existing_pin_side_or_polarity_conflict"})
            continue
        points, preserved = {}, []
        for pin in item["pins"]:
            number = str(pin["number"])
            point = model["pins"]["pin_" + number]["point"]
            x, y = pin["point"]
            centre = item["centre"]
            outward = [2 * x - centre[0], 2 * y - centre[1]]
            supported = contact_colour_supported(red, green, {"x": x, "y": origin - y},
                {"x": outward[0], "y": origin - outward[1]}, origin)
            points[number] = list(pin["point"] if supported else point)
            if supported:
                preserved.append(number)
        if len(preserved) == 2 or all(math.dist(p["point"], points[str(p["number"])]) <= .5
                                      for p in item["pins"]):
            report["preserved"].append(cid)
            continue
        report["updates"].append({"component": cid, "evidence": model, "points": points,
            "preserved_pin_numbers": preserved,
            "regions": row["regions"],
            "lead_segments": [[p["body_point"], p["point"]] for p in model["pins"].values()]})
    return report


def rebuild_diode_contacts(rgb, texts, detections, components, pins, pin_points, boxes,
                           baseline, wire_settings, extraction_options, topology_settings):
    from .resistor_contact_geometry import rebuild_contact_points
    review = plan_diode_contacts(rgb, detections, baseline["junctions"])
    return rebuild_contact_points(rgb, texts, detections, components, pins, pin_points, boxes,
                                  baseline, wire_settings, extraction_options, topology_settings, review)
