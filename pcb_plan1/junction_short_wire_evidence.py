"""Read-only colour-role evidence for short wires near measured junctions.

This observer does not authorize edges, change network membership or fill pixels.
"""
import math

import numpy as np

from .power import _red_mask
from .raw_junction_disks import raw_junction_disks
from .short_wire_review import raw_colour_connected


def observe_junction_short_wire(rgb, segment, *, body_boxes=()):
    """Separate independently measured node pixels from visible green wire pixels.

    All coordinates, including body_boxes, are image coordinates. Callers must
    independently check endpoint ownership, network identity and duplicate edges.
    """
    rejected = lambda reason: dict(accepted=False, reason=reason,
                                  prediction_mutation_authorized=False)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] * rgb.shape[1] > 16_000_000:
        return rejected('image_budget_or_shape')
    points = np.asarray(segment, dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return rejected('invalid_segment')
    length = math.dist(*points)
    if not 8 <= length < 32:
        return rejected('outside_length_range')
    if min(abs(points[0] - points[1])) > 1:
        return rejected('not_axis_aligned')
    samples = np.rint(np.linspace(*points, math.ceil(length) + 1)).astype(int)
    x, y = samples.T
    if (x < 0).any() or (x >= rgb.shape[1]).any() or (y < 0).any() or (y >= rgb.shape[0]).any():
        return rejected('out_of_bounds')
    for left, top, right, bottom in body_boxes:
        if ((x >= left) & (x <= right) & (y >= top) & (y <= bottom)).any():
            return rejected('component_body_intersection')
    red = _red_mask(rgb)
    labels, disks = raw_junction_disks(red)
    if len(disks) > 512:
        return rejected('node_budget')
    window = np.zeros_like(red)
    used = []
    for label, disk in disks.items():
        left, top, right, bottom = disk['bbox']
        if not ((x >= left - 2) & (x < right + 2) &
                (y >= top - 2) & (y < bottom + 2)).any():
            continue
        if labels[round(disk['centre'][1]), round(disk['centre'][0])] != label:
            continue
        used.append(disk)
        window[max(0, top - 2):bottom + 2, max(0, left - 2):right + 2] = True
    if not used:
        return rejected('no_measured_filled_node')
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    interior = ~window[y, x]
    if interior.sum() < 3:
        return rejected('insufficient_visible_wire')
    fraction = float(green[y[interior], x[interior]].mean())
    if fraction < .5:
        return rejected('wire_interior_not_green')
    chromatic = ((np.maximum(p[:, :, 0], p[:, :, 1]) > p[:, :, 2] + 25) &
                 (p.max(axis=2) - p.min(axis=2) > 25))
    blends = chromatic & window & ~red & ~green
    if not raw_colour_connected(red | blends, green, segment):
        return rejected('raw_pixels_disconnected')
    return dict(accepted=True, reason='observed_node_and_wire_pixels', nodes=used,
                wire_interior_green_fraction=fraction,
                interior_pixel_count=int(interior.sum()),
                blend_points=[[int(xx), int(yy)] for xx, yy in samples if blends[yy, xx]],
                prediction_mutation_authorized=False)
