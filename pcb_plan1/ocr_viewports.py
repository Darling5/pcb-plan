"""Preserve actual local OCR viewport bounds without changing recognition pixels."""
import math
import copy
from collections import Counter


def with_viewports(reader):
    def read(rgb, bbox, padding=32, **kwargs):
        h, w = rgb.shape[:2]
        viewport = [max(0, math.floor(bbox[0]-padding)), max(0, math.floor(bbox[1]-padding)),
                    min(w, math.ceil(bbox[2]+padding)), min(h, math.ceil(bbox[3]+padding))]
        return [dict(text, viewport_bbox=list(viewport)) for text in reader(rgb, bbox, padding=padding, **kwargs)]
    return read


def complete_number(text, margin=1):
    viewport = text.get('viewport_bbox')
    box = text.get('bbox')
    if not isinstance(viewport, (list, tuple)) or len(viewport) != 4 or box is None:
        return False
    return (box[0]-viewport[0] > margin and box[1]-viewport[1] > margin and
            viewport[2]-box[2] > margin and viewport[3]-box[3] > margin)


def retain_baseline(primary, additions, tolerance=2):
    result = copy.deepcopy(primary)
    counts = Counter(p['number'] for p in additions)
    for pin in additions:
        if counts[pin['number']] != 1:
            continue
        if any(p['number'] == pin['number'] or math.dist(p['point'], pin['point']) <= tolerance for p in primary):
            continue
        if sum(math.dist(p['point'], pin['point']) <= tolerance for p in additions) != 1:
            continue
        result.append(copy.deepcopy(pin))
    return result
