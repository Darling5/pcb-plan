"""Visible header agreement and complete numbered-bank ownership proposals."""
import math
import re
from collections import Counter

import cv2


def reference_views(rgb, text):
    left, top = math.floor(text["bbox"][0]) - 2, math.floor(text["bbox"][1]) - 2
    right, bottom = math.ceil(text["bbox"][2]) + 2, math.ceil(text["bbox"][3]) + 2
    if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
        return None
    crop = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    return {"bounds": [left, top, right, bottom],
            "views": [cv2.resize(view, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                      for view in (crop, gray)]}


def agreed_reference(readings):
    if len(readings) != 2:
        return None
    words = [str(r["text"]).strip() for r in readings]
    if (words[0] != words[1] or
            not re.fullmatch(r"[A-Z][A-Z0-9_]*[0-9][A-Z]?", words[0], re.I) or
            any(not math.isfinite(r["score"]) or r["score"] < .9 for r in readings)):
        return None
    return words[0]


def propose_owned_banks(banks, number_reviews, header_reviews):
    """Propose only complete numbered groups; do not emit official components.

    The predicate proves an observation grouping, not hidden pin names, part
    semantics, a complete schematic or independently verified OCR correctness.
    """
    proposals, rejected = [], []
    for index, bank in enumerate(banks):
        headers = [r for r in header_reviews if r["bank"] == index]
        refs = [agreed_reference(r["readings"]) for r in headers]
        if len(bank["header_evidence"]) != 1 or len(refs) != 1 or refs[0] is None:
            rejected.append({"bank": index, "reason": "no_unique_confirmed_header"})
            continue
        records = [r for r in number_reviews if r["bank"] == index]
        indices = Counter(r["row"] for r in records)
        if (len(bank["rows"]) < 3 or set(indices) != set(range(len(bank["rows"]))) or
                any(n != 1 for n in indices.values()) or
                any(r["number"] is None for r in records)):
            rejected.append({"bank": index, "reason": "incomplete_visible_numbers"})
            continue
        records.sort(key=lambda r: r["row"])
        numbers = [r["number"] for r in records]
        if len(set(numbers)) != len(numbers):
            rejected.append({"bank": index, "reason": "repeated_numbers"})
            continue
        if any(r["point"] != bank["rows"][r["row"]]["point"] for r in records):
            raise ValueError("Number evidence belongs to another geometry")
        proposals.append({"bank": index, "reference": refs[0], "page_reference": bank["reference"],
                          "pins_observed": [{"number": r["number"], "point": r["point"]} for r in records],
                          "proposal_only": True, "pin_names_verified": False})
    duplicates = Counter(p["reference"] for p in proposals)
    accepted = []
    for proposal in proposals:
        if duplicates[proposal["reference"]] != 1:
            rejected.append({"bank": proposal["bank"], "reason": "duplicate_reference_groups"})
        else:
            accepted.append(proposal)
    return {"proposals": accepted, "rejected": rejected}
