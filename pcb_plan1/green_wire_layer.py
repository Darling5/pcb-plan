"""Raw-green wire geometry, without electrical ownership or junction verdicts."""
import math

import cv2
import numpy as np

from .power import _red_mask
from .short_wire_review import raw_colour_connected
from .wire import _runs, cut_runs


def observed_red_cores(rgb, boxes):
    """A component category alone cannot authorize erasing its whole rectangle."""
    contours, _ = cv2.findContours(_red_mask(rgb).astype(np.uint8),
                                   cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rectangles = []
    for contour in contours:
        polygon = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if min(width, height) < 6 or cv2.contourArea(contour) < .8 * (width - 1) * (height - 1):
            continue
        corners = [(x, y), (x + width - 1, y), (x, y + height - 1), (x + width - 1, y + height - 1)]
        if all(min(math.dist(p[0], c) for c in corners) <= 3 for p in polygon):
            rectangles.append([x, y, x + width - 1, y + height - 1])
    # Perimeter-relative polygon simplification can collapse a tall thin frame
    # into two points. Verify all four observed sides/corners independently;
    # component type or aspect ratio never grants a core on its own.
    from .segment import _rectangle_red_coverage
    red=_red_mask(rgb);height,width=red.shape
    def closed_sides(box):
        if len(box)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in box):return False
        a,b,c,d=map(round,box)
        if not 2<=a<c<width-2 or not 2<=b<d<height-2 or min(c-a,d-b)<8:return False
        return (_rectangle_red_coverage(red,box)>=.97 and
                all(red[y-2:y+3,x-2:x+3].any() for x,y in [(a,b),(a,d),(c,b),(c,d)]))
    return [list(box) for box in boxes if any(max(abs(a-b) for a,b in zip(box,r))<=3 for r in rectangles)
            or closed_sides(box)]


def green_wire_mask(rgb, blocked_boxes=(), *, verified_pixels=None):
    pixels = rgb.astype(np.int16)
    raw = (pixels[:, :, 1] > pixels[:, :, 0] + 25) & (pixels[:, :, 1] > pixels[:, :, 2] + 25)
    mask = raw.copy()
    if verified_pixels is not None:
        if verified_pixels.shape != mask.shape or verified_pixels.dtype != np.bool_:
            raise ValueError("Verified wire pixels must be a same-size boolean mask")
        mask |= verified_pixels
    height, width = mask.shape
    for a, b, c, d in blocked_boxes:
        if not all(math.isfinite(v) for v in (a, b, c, d)) or not a < c or not b < d:
            raise ValueError("Finite positive symbol core required")
        mask[max(0, math.floor(b)):min(height, math.ceil(d)),
             max(0, math.floor(a)):min(width, math.ceil(c))] = False
    return raw, mask


def green_wire_segments(rgb, *, blocked_boxes=()):
    """Extract observed short strokes; no gaps, red symbols or network merges.

    Three raster pixels are the observation floor, not a capacitor discriminator.
    Intersections are geometric cuts only and need a separate electrical review.
    """
    raw, mask = green_wire_mask(rgb, blocked_boxes)
    geometry = wire_mask_segments(mask)
    geometry["counts"].update(raw_green_pixels=int(raw.sum()), kept_green_pixels=int(mask.sum()))
    return {**geometry, "coordinate_system": "image_top_left", "electrical_repair_authorized": False,
            "limitations": ["No text ownership, diagonal recovery or complete symbol classification.",
                            "Green symbols and green text can still be false candidates.",
                            "Potential intersections have no electrical connectivity verdict."]}


def _middle_width(mask, segment):
    horizontal = segment[0][1] == segment[1][1]
    x, y = map(round, np.mean(segment, axis=0))
    for shift in (0, -1, 1):
        xx, yy = (x, y + shift) if horizontal else (x + shift, y)
        if not (0 <= xx < mask.shape[1] and 0 <= yy < mask.shape[0] and mask[yy, xx]):
            continue
        width = 1
        for direction in (-1, 1):
            for step in range(1, 9):
                a, b = (xx, yy + direction * step) if horizontal else (xx + direction * step, yy)
                if not (0 <= a < mask.shape[1] and 0 <= b < mask.shape[0] and mask[b, a]):
                    break
                width += 1
        return width
    return 0


def wire_mask_segments(mask, *, elongated_only=False):
    horizontal = _runs(mask.astype(np.uint8), True, 3, 5)
    vertical = _runs(mask.astype(np.uint8), False, 3, 5)
    blank = np.zeros_like(mask)
    segments, rejected = [], 0
    seen = set()
    for segment, _ in cut_runs(horizontal, vertical):
        if math.dist(*segment) < 2:
            continue
        if elongated_only:
            width = _middle_width(mask, segment)
            if width == 0 or math.dist(*segment) < 3 * width:
                continue
        identity = tuple(sorted(tuple(p) for p in segment))
        if identity in seen:
            continue
        seen.add(identity)
        if not raw_colour_connected(mask, blank, segment):
            rejected += 1
            continue
        segments.append(segment)
    crossings = {}
    for h in horizontal:
        for v in vertical:
            if h["a"] <= v["fixed"] <= h["b"] and v["a"] <= h["fixed"] <= v["b"]:
                point = (v["fixed"], h["fixed"])
                interior = min(v["fixed"] - h["a"], h["b"] - v["fixed"],
                               h["fixed"] - v["a"], v["b"] - h["fixed"]) >= 3
                crossings[point] = crossings.get(point, False) or interior
    return {"segments": segments,
            "potential_crossings": [{"point": list(point), "connected": None,
                "kind": "interior_x" if crossings[point] else "endpoint_join"}
                for point in sorted(crossings)],
            "counts": {"horizontal_runs": len(horizontal), "vertical_runs": len(vertical),
                       "segments": len(segments), "rejected_raw_gap": rejected}}
