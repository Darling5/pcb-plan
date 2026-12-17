"""Bounded, opt-in image-only recovery of missing or pin-bound IC models."""
import math
import re

from .power import classify_power_label
from .visible_ic_pins import NUMBER


def centre(box):
    a, b, c, d = box
    return (a + c) / 2, (b + d) / 2


def inside_box(text, items):
    x, y = centre(text["bbox"])
    return any(item["type"] == "box" and item["bbox"][0] <= x <= item["bbox"][2]
               and item["bbox"][1] <= y <= item["bbox"][3] for item in items)


def model_like(token, known):
    if token.upper() in known:
        return True
    if NUMBER.fullmatch(token) or classify_power_label(token) is not None:
        return False
    return bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+/\-]{5,63}", token)
        and re.search(r"[0-9]", token) and re.search(r"[A-Za-z]", token))


def suspect_model(item, texts, items, known):
    token = item.get("name")
    if token is None:
        return True
    if token.upper() in known:
        return False
    if NUMBER.fullmatch(token):
        return True
    if any(pin.get("name") == token for pin in item.get("pins", [])):
        return True
    return not model_like(token, known) and any(
        text["text"].strip() == token and inside_box(text, items) for text in texts)


def anchor_side(item):
    anchor = (item.get("text_anchor") or {}).get("bbox")
    if anchor is None:
        return None
    y = centre(anchor)[1]
    if 0 <= item["bbox"][1] - y <= 120:
        return "above"
    if 0 <= y - item["bbox"][3] <= 120:
        return "below"
    return None


def header_bounds(item, width, height, tight=False):
    a, b, c, d = item["bbox"]
    anchor = item["text_anchor"]["bbox"]
    below = anchor_side(item) == "below"
    if tight:
        x = centre(anchor)[0]
        reach = max(80, 4 * (anchor[2] - anchor[0]))
        after = max(40, 3 * (anchor[3] - anchor[1])) if below else 40
        return [max(0, min(a - 16, x - reach)), max(0, anchor[1] - 12),
                min(width - 1, max(c + 16, x + reach)), min(height - 1, anchor[3] + after)]
    if below:
        return [max(0, min(a, anchor[0]) - 16), max(0, min(d - 24, anchor[1] - 24)),
                min(width - 1, max(c, anchor[2]) + 16),
                min(height - 1, max(d + 96, anchor[3] + 40))]
    return [max(0, min(a, anchor[0]) - 16), max(0, min(b - 96, anchor[1] - 24)),
            min(width - 1, max(c, anchor[2]) + 16),
            min(height - 1, max(b + 24, anchor[3] + 24))]


def near_anchor(text, item):
    anchor = (item.get("text_anchor") or {}).get("bbox")
    if anchor is None:
        return False
    x, y = centre(text["bbox"])
    stacked = (abs(x - centre(anchor)[0]) <= max(24, 2 * (anchor[2] - anchor[0]))
               and anchor[3] - 2 <= y <= anchor[3] + max(28, 3 * (anchor[3] - anchor[1])))
    inline = (anchor_side(item) is not None
              and abs(y - centre(anchor)[1]) <= max(4, (anchor[3] - anchor[1]) / 2)
              and item["bbox"][0] <= x <= item["bbox"][2]
              and .4 * (anchor[3] - anchor[1]) <= text["bbox"][3] - text["bbox"][1]
              <= 2 * (anchor[3] - anchor[1]))
    return stacked or inline


def agreed_model(views, item, items, known):
    if len(views) != 2:
        return None
    eligible = []
    for view in views:
        anchors = [t for t in view if t.get("score", 0) >= .9
                   and t["text"].strip() == item["designator"]
                   and math.dist(centre(t["bbox"]), centre(item["text_anchor"]["bbox"])) <= 3]
        if len(anchors) != 1:
            return None
        candidates = []
        for text in view:
            token = text["text"].strip()
            a, b, c, d = text["bbox"]
            if (text.get("score", 0) < .9 or c - a < 1.5 * (d - b)
                    or not model_like(token, known) or inside_box(text, items)
                    or not near_anchor(text, item)):
                continue
            owners = [other for other in items if other["type"] == "box" and near_anchor(text, other)]
            if len(owners) != 1 or owners[0] is not item:
                continue
            candidates.append(text)
        if len(candidates) != 1:
            return None
        eligible.append(candidates[0])
    first, second = eligible
    if (first["text"].strip() != second["text"].strip()
            or math.dist(centre(first["bbox"]), centre(second["bbox"])) > 3):
        return None
    return first["text"].strip()


def recover_ic_models(items, rgb, texts, ocr, known=(), max_boxes=4):
    report = {"examined": 0, "models_changed": 0, "warnings": [], "changes": []}
    if not callable(getattr(ocr, "read_box_labels", None)):
        return report
    known = {token.upper() for token in known}
    height, width = rgb.shape[:2]
    for item in items:
        if (item["type"] != "box" or report["examined"] >= max_boxes
                or not suspect_model(item, texts, items, known)):
            continue
        if anchor_side(item) is None:
            continue
        report["examined"] += 1
        try:
            views = [ocr.read_box_labels(rgb, header_bounds(item, width, height, tight), padding=0)
                     for tight in (False, True)]
            model = agreed_model(views, item, items, known)
            if model is not None and model != item.get("name"):
                report["changes"].append({"designator": item["designator"],
                                          "before": item.get("name"), "after": model})
                item["name"] = model
                report["models_changed"] += 1
        except Exception as exc:
            report["warnings"].append({"type": "ic_model_review_failed",
                                       "designator": item.get("designator"),
                                       "error_type": type(exc).__name__})
    return report
