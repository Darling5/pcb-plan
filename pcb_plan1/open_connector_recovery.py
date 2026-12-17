"""Opt-in image-only connector recovery with an explicit unverified name policy."""
import copy
import re

from .io_utils import require
from .open_pin_banks import associate_visible_text, find_open_pin_banks
from .pin_bank_numbers import agreed_number, number_views
from .pin_bank_ownership import propose_owned_banks, reference_views


def _model_text(bank, texts):
    header = bank["header_evidence"][0]
    x1, y1, x2, _ = bank["bounds"]
    middle = (header["bbox"][1] + header["bbox"][3]) / 2
    options = [t["text"].strip() for t in texts if t is not header and t.get("score", 0) >= .85 and
               middle < (t["bbox"][1] + t["bbox"][3]) / 2 < y1 and
               x1 - 15 <= (t["bbox"][0] + t["bbox"][2]) / 2 <= x2 + 15 and
               re.fullmatch(r"[A-Za-z][A-Za-z0-9_()+/.-]+", t["text"].strip())]
    return options[0] if len(options) == 1 else None


def recover_open_connectors(detections, rgb, texts, recognize, *, pin_name_policy):
    require(pin_name_policy == "visible_number_unverified", "Explicit experimental pin-name policy required")
    result = copy.deepcopy(detections)
    report = {"added": [], "replaced": [], "withheld": [], "warnings": [],
              "pin_name_policy": pin_name_policy, "ocr_views": 0, "pin_names_verified": False}
    if not callable(recognize):
        report["warnings"].append({"type": "open_connector_recognizer_unavailable"})
        return result, report
    banks = associate_visible_text(find_open_pin_banks(rgb), texts)
    eligible = [i for i, bank in enumerate(banks) if len(bank["header_evidence"]) == 1]
    if len(eligible) > 32:
        report["warnings"].append({"type": "open_connector_header_budget_exceeded"})
        return result, report
    numbers, headers, jobs = [], [], []
    for bi in eligible:
        bank = banks[bi]
        for ri, row in enumerate(bank["rows"]):
            crop = number_views(rgb, bank, row)
            if crop is None:
                continue
            record = {"bank": bi, "row": ri, "point": row["point"],
                      "page_number": bank["observations"][ri]["number"], "readings": []}
            numbers.append(record)
            jobs.extend((record, view) for view in crop["views"])
        crop = reference_views(rgb, bank["header_evidence"][0])
        if crop is not None:
            record = {"bank": bi, "readings": []}
            headers.append(record)
            jobs.extend((record, view) for view in crop["views"])
    if len(numbers) > 128 or len(jobs) > 320:
        report["warnings"].append({"type": "open_connector_number_budget_exceeded"})
        return result, report
    # A failed batch cannot leave partially inserted components.
    try:
        readings = recognize([view for _, view in jobs])
        require(len(readings) == len(jobs), "Open connector recognition length mismatch")
        for (record, _), reading in zip(jobs, readings):
            record["readings"].append(reading)
        for record in numbers:
            record["number"] = agreed_number(record["readings"], record["page_number"])
        ownership = propose_owned_banks(banks, numbers, headers)
    except Exception as error:
        report["warnings"].append({"type": "open_connector_recognition_failed", "detail": str(error)})
        return result, report
    report["ocr_views"] = len(jobs)
    report["withheld"] = ownership["rejected"]
    for proposal in ownership["proposals"]:
        cid = proposal["reference"]
        existing = [i for i, d in enumerate(result) if d["designator"] == cid]
        if len(existing) > 1 or existing and result[existing[0]]["type"] == "box":
            report["withheld"].append({"reference": cid, "reason": "existing_box_or_ambiguous_identity"})
            continue
        bank = banks[proposal["bank"]]
        header = bank["header_evidence"][0]
        if existing and result[existing[0]].get("text_anchor") != header:
            report["withheld"].append({"reference": cid, "reason": "different_existing_anchor"})
            continue
        a, top, b, bottom = bank["bounds"]
        box = [max(0., a - 4.), max(0., top - 4.),
               min(float(rgb.shape[1]), b + 2.), min(float(rgb.shape[0]), bottom + 4.)]
        item = {"designator": cid, "type": "box", "name": _model_text(bank, texts), "value": None,
                "bbox": box, "centre": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
                "orientation": "box", "text_anchor": header, "score": float(header["score"]),
                "pins": [{"number": p["number"], "name": p["number"], "point": list(p["point"])}
                         for p in proposal["pins_observed"]], "open_connector_evidence": True}
        if existing:
            result[existing[0]] = item
            report["replaced"].append(cid)
        else:
            result.append(item)
            report["added"].append(cid)
    if report["added"] or report["replaced"]:
        report["warnings"].append({"type": "unverified_open_connector_pin_names",
                                   "policy": pin_name_policy, "components": report["added"] + report["replaced"]})
    return result, report
