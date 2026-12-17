"""Read-only proof of a vertical straight/curved capacitor core.

The hint only bounds the search. This observer assigns no pin identity and
authorizes no output mutation; a red stem continuing into a ground symbol is
deliberately not treated as a measured terminal.
"""
import math

import cv2
import numpy as np

from .capacitor_geometry import _polar_plate_centre
from .power import _red_mask


def observe_polar_capacitor_core(rgb, centre):
    rejected = {"accepted": False, "pin_identity_verified": False,
                "prediction_mutation_authorized": False}
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
            or rgb.dtype != np.uint8 or rgb.shape[0]*rgb.shape[1] > 16_000_000):
        return rejected
    if (not isinstance(centre, (list, tuple)) or len(centre) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in centre)):
        return rejected
    red = _red_mask(rgb)
    measured = _polar_plate_centre(red, *centre)
    if measured is None:
        return rejected
    cx, cy = map(round, measured)
    # Existing plate proposals use this pixel scale. Other scales/orientations
    # abstain rather than stretching an incomplete core into a match.
    x0, x1, y0, y1 = cx-18, cx+19, cy-9, cy+14
    if x0 < 0 or y0 < 6 or x1 > rgb.shape[1] or y1+6 > rgb.shape[0]:
        return rejected
    view = red[y0:y1, x0:x1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(view.astype(np.uint8), connectivity=8)
    parts = []
    for label in range(1, len(stats)):
        xx, yy, width, height, area = map(int, stats[label])
        if width >= 24 and area >= 24:
            parts.append((label, xx, yy, width, height))
    if len(parts) != 2:
        return rejected
    bar, arc = sorted(parts, key=lambda part: part[2])
    bl, bx, by, bw, bh = bar
    al, ax, ay, aw, ah = arc
    if (not 24 <= bw <= 35 or not 24 <= aw <= 35
            or abs((bx+(bw-1)/2)-(ax+(aw-1)/2)) > 2):
        return rejected
    bar_rows = labels == bl
    wide = np.flatnonzero(bar_rows.sum(axis=1) >= .8*bw)
    if (not 2 <= len(wide) <= 4 or np.any(np.diff(wide) != 1)
            or wide[-1] != by+bh-1 or not 4 <= ay-wide[-1]-1 <= 10):
        return rejected
    # A hollow arch opens downwards: both arms move out from the apex.
    arc_rows = labels == al
    apex = ay
    arms = []
    for yy in range(apex, min(y1-y0, apex+11)):
        indices = np.flatnonzero(arc_rows[yy])
        left, right = indices[indices < cx-x0-3], indices[indices > cx-x0+3]
        if len(left) and len(right):
            if len(left) > 8 or len(right) > 8:
                return rejected
            arms.append((yy, int(left[0]), int(right[-1])))
    if (len(arms) < 4 or arms[-1][1] > arms[0][1]-3
            or arms[-1][2] < arms[0][2]+3
            or any(b[1] > a[1]+1 or b[2] < a[2]-1 for a,b in zip(arms,arms[1:]))):
        return rejected
    # Both plates need real central red lead stubs; no dilation or gap fill.
    top = y0+int(wide[0]); bottom = y0+arms[-1][0]
    for ys in (range(top-6, top), range(bottom+1, bottom+7)):
        if any(not red[y, cx-1:cx+2].any() for y in ys):
            return rejected
    green = ((rgb[:,:,1].astype(int) > rgb[:,:,0].astype(int)+25)
             & (rgb[:,:,1].astype(int) > rgb[:,:,2].astype(int)+25))
    if green[y0:y1,x0:x1].any():
        return rejected
    return {**rejected, "accepted": True, "kind": "vertical_polar_capacitor_core",
            "coordinate_system": "image_top_left", "centre": list(measured),
            "body_bbox": [x0+min(bx,ax),top,x0+max(bx+bw,ax+aw)-1,bottom],
            "body_contacts": [[float(cx),float(top)], [float(cx),float(bottom)]],
            "terminal_contacts": None}
