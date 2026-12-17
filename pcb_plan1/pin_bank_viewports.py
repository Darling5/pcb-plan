"""Bounded image-only viewports for large, partially read symbol banks."""
import math


def bank_viewports(box, image_size, *, span=320, overlap=64, depth=96, budget=32):
    width, height = image_size
    if any(type(v) is not int for v in (width, height, span, overlap, depth, budget)):
        raise ValueError('Viewport dimensions and budget must be integers')
    if not (width > 0 and height > 0 and 64 <= span <= 512 and 0 <= overlap < span
            and 16 <= depth <= 128 and 1 <= budget <= 64):
        raise ValueError('Invalid bank viewport limits')
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        raise ValueError('Finite body rectangle required')
    a, b, c, d = box
    if not 0 <= a < c < width or not 0 <= b < d < height:
        raise ValueError('Body rectangle must be inside the image')
    plans = []
    for side in ('left', 'right', 'top', 'bottom'):
        vertical = side in ('left', 'right')
        start, end = (b, d) if vertical else (a, c)
        edge = {'left': a, 'right': c, 'top': b, 'bottom': d}[side]
        cursor = math.floor(start)
        while cursor < end:
            stop = min(math.ceil(end), cursor+span)
            bounds = ([edge-depth, cursor, edge+depth, stop] if vertical else
                      [cursor, edge-depth, stop, edge+depth])
            bounds = [max(0, math.floor(bounds[0])), max(0, math.floor(bounds[1])),
                      min(width, math.ceil(bounds[2])), min(height, math.ceil(bounds[3]))]
            plans.append(dict(side=side, bbox=bounds, rotation_turns=[0] if vertical else [1, 3]))
            if stop >= end:
                break
            cursor = stop-overlap
    if len(plans) > budget:
        return dict(plans=[], budget_exceeded=True, required=len(plans), budget=budget,
                    pin_creation_authorized=False)
    return dict(plans=plans, budget_exceeded=False, required=len(plans), budget=budget,
                pin_creation_authorized=False)
