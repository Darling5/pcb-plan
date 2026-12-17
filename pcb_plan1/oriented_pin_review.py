"""Opt-in, bounded image-only review for empty geometry-promoted IC boxes."""
import itertools
import math
import re

import cv2
import numpy as np

from .ic_ocr_review import soft_crop, supplement
from .power import _red_mask
from .visible_ic_pins import NUMBER, explicit_numbered_pins


def rotate_box(box, width, height, quarter_turns):
    a, b, c, d = box
    if quarter_turns == 0:
        return [a, b, c, d]
    if quarter_turns == 1:
        return [b, width - 1 - c, d, width - 1 - a]
    if quarter_turns == 2:
        return [width - 1 - c, height - 1 - d, width - 1 - a, height - 1 - b]
    if quarter_turns == 3:
        return [height - 1 - d, a, height - 1 - b, c]
    raise ValueError("Only orthogonal quarter turns are supported")


def restore_box(box, width, height, quarter_turns):
    if quarter_turns == 2:
        return rotate_box(box, width, height, 2)
    return rotate_box(box, height, width, (4 - quarter_turns) % 4)


def oriented_texts(view, horizontal):
    result = list(horizontal)
    for text in view:
        a, b, c, d = text["bbox"]
        token = text["text"].strip()
        if NUMBER.fullmatch(token) or (d - b > 1.4 * (c - a) and re.search(r"[A-Za-z]", token)):
            result.append(text)
    return result


def coloured_rereads(ocr, rgb, texts):
    jobs = [(text, soft_crop(rgb, text["bbox"])) for text in texts]
    jobs = [(text, crop) for text, crop in jobs if crop is not None]
    if not jobs:
        return []
    result = ocr.engine.recognize_txt([cv2.cvtColor(crop, cv2.COLOR_RGB2BGR) for _, crop in jobs])
    if (result.txts is None or result.scores is None or
            len(result.txts) != len(jobs) or len(result.scores) != len(jobs)):
        raise ValueError("Incomplete colour-separated rereads")
    return [{**text, "text": str(token), "score": float(score), "source": "colour_crop_reread"}
            for (text, _), token, score in zip(jobs, result.txts, result.scores) if float(score) >= .9]


def agreed_pins(views):
    proposals = {}
    for first, second in itertools.combinations(views, 2):
        for pin in supplement([], first, second):
            proposals.setdefault(pin["number"], []).append(pin)
    result = []
    for choices in proposals.values():
        pin = choices[0]
        if all(other["name"] == pin["name"] and
               math.dist(other["point"], pin["point"]) <= 2 for other in choices):
            result.append(pin)
    return [pin for pin in result if not any(
        other is not pin and math.dist(other["point"], pin["point"]) <= 2 for other in result)]


def recover_oriented_pins(detections, rgb, global_texts, ocr, max_boxes=4):
    report = {"boxes_examined": 0, "pins_added": 0, "warnings": []}
    if not callable(getattr(ocr, "read_box_labels", None)) or not hasattr(ocr, "engine"):
        return report
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    ink = ((pixels.max(axis=2) < 190) & (pixels[:, :, 1] > pixels[:, :, 0] + 25) &
           (pixels[:, :, 2] > pixels[:, :, 0] + 25))
    height, width = rgb.shape[:2]
    for item in detections:
        if (item.get("type") != "box" or not item.get("geometry_box_override") or
                item.get("pins") or report["boxes_examined"] >= max_boxes):
            continue
        a, b, c, d = item["bbox"]
        anchor = (item.get("text_anchor") or {}).get("bbox")
        if (anchor is None or b <= (anchor[1] + anchor[3]) / 2 <= d or
                not 0 < max(c - a, d - b) <= 400):
            continue
        report["boxes_examined"] += 1
        try:
            horizontal = [t for t in global_texts if t.get("score", 0) >= .9
                          and t["bbox"][2] - t["bbox"][0] > t["bbox"][3] - t["bbox"][1]
                          and a <= (t["bbox"][0] + t["bbox"][2]) / 2 <= c
                          and b <= (t["bbox"][1] + t["bbox"][3]) / 2 <= d
                          and re.search(r"[A-Za-z]", t["text"])]
            rereads = coloured_rereads(ocr, rgb, horizontal)
            confirmed = [t for t in horizontal if any(
                other["bbox"] == t["bbox"] and other["text"] == t["text"] for other in rereads)]
            views = []
            for turn in (0, 1, 3):
                rotated = np.ascontiguousarray(np.rot90(rgb, turn))
                bounds = rotate_box(item["bbox"], width, height, turn)
                texts = ocr.read_box_labels(rotated, bounds)
                texts = [{**t, "bbox": restore_box(t["bbox"], width, height, turn)} for t in texts]
                views.append(explicit_numbered_pins(item, oriented_texts(texts, confirmed), red,
                                                    label_ink=ink))
            pins = agreed_pins(views)
            if pins:
                item["pins"] = pins
                report["pins_added"] += len(pins)
        except Exception as exc:
            report["warnings"].append({"type": "oriented_pin_review_failed",
                                       "designator": item.get("designator"),
                                       "error_type": type(exc).__name__})
    return report
