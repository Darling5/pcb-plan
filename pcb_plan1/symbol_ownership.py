"""Local enclosure evidence, independent of component emission eligibility."""
import math

import cv2
import numpy as np

from .io_utils import require
from .power import _red_mask


def enclosure_evidence(rgb, candidate_box):
    """Return possible enclosing symbol regions, never a component type verdict.

    No evidence does not confirm a ground. A circled ground is also enclosed:
    callers must resolve its semantics rather than treating this as a blacklist.
    The raw red mask is not closed or dilated to manufacture an outline.
    """
    require(isinstance(candidate_box, (list, tuple)) and len(candidate_box) == 4 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in candidate_box), "Candidate box must contain four finite numbers")
    a, b, c, d = map(float, candidate_box)
    require(a < c and b < d, "Candidate box must have positive area")
    height, width = rgb.shape[:2]
    require(0 <= a < c <= width and 0 <= b < d <= height, "Candidate box is outside image")
    span = max(c - a, d - b)
    left, top = max(0, math.floor(a - 2 * span)), max(0, math.floor(b - 2 * span))
    right, bottom = min(width, math.ceil(c + 2 * span)), min(height, math.ceil(d + 2 * span))
    red = _red_mask(rgb[top:bottom, left:right]).astype(np.uint8)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centre = ((a + c) / 2 - left, (b + d) / 2 - top)
    samples = [(x - left, y - top) for x in (a, (a + c) / 2, c)
               for y in (b, (b + d) / 2, d)]
    evidence = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # A clipped contour or page frame cannot establish local ownership.
        if x == 0 or y == 0 or x + w == red.shape[1] or y + h == red.shape[0]:
            continue
        area = float(cv2.contourArea(contour))
        if area <= (c - a) * (d - b) or max(w, h) > 4 * span:
            continue
        if cv2.pointPolygonTest(contour, centre, False) <= 0:
            continue
        evidence.append({"kind": "possible_enclosing_symbol",
                         "bbox": [x + left, y + top, x + w + left, y + h + top],
                         "outline_area": area,
                         "candidate_sample_count_inside": sum(
                             cv2.pointPolygonTest(contour, p, False) >= 0 for p in samples),
                         "candidate_sample_count": len(samples),
                         "type_resolved": False})
    return sorted(evidence, key=lambda item: (item["outline_area"], item["bbox"]))


def ground_connectivity_anchors(rgb, detections):
    """Abstain from new contact recovery on unresolved ownership evidence."""
    anchors, accepted, withheld = [], [], []
    for item in detections:
        if item.get("type") != "gnd" or item.get("power_tip") is None:
            continue
        box = item.get("output_bbox") or item.get("bbox")
        record = {"component": item["designator"], "point": list(item["power_tip"]), "bbox": box}
        try:
            evidence = enclosure_evidence(rgb, box)
        except ValueError:
            withheld.append({**record, "reason": "unverifiable_symbol_box", "evidence": []})
            continue
        if evidence:
            withheld.append({**record, "reason": "unresolved_symbol_ownership", "evidence": evidence})
            continue
        anchors.append(list(item["power_tip"]))
        accepted.append(record)
    return anchors, {"considered": len(accepted) + len(withheld),
                     "eligible_for_existing_contact_checks": accepted, "withheld": withheld,
                     "boundary": "No enclosure evidence is not a ground-type confirmation; existing symbols remain unchanged."}
