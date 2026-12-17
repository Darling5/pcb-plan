"""Observe straight red leads meeting green wires outside a source circle.

This stage has no model, pin-number, or netlist authority. In particular, the
connected red artwork inside a symbol never implies electrical connectivity.
"""
import math
import numpy as np
from .power import _red_mask


def observe_circular_contacts(rgb, body):
    cx, cy = map(float, body['centre'])
    radius = float(body['radius'])
    if not all(math.isfinite(v) for v in (cx, cy, radius)) or radius < 3:
        raise ValueError('Finite source circle required')
    height, width = rgb.shape[:2]
    if cx-radius < 0 or cy-radius < 0 or cx+radius >= width or cy+radius >= height:
        raise ValueError('Source circle outside image')
    red = _red_mask(rgb)
    pixels = np.asarray(rgb).astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0]+25)
             & (pixels[:, :, 1] > pixels[:, :, 2]+20)
             & (pixels[:, :, 1] > 65))
    # Raster colour interpolation can leave one red/green mixture at a seam.
    # Require both pigments and low blue; a blank or pale body fill is no bridge.
    mixed = ((pixels[:, :, 0] > 20) & (pixels[:, :, 1] > 20)
             & (np.minimum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+20)
             & (pixels[:, :, 2]*4 < pixels[:, :, 0]+pixels[:, :, 1]))
    contacts = []
    for side, horizontal, sign in [('left', True, -1), ('right', True, 1),
                                    ('top', False, -1), ('bottom', False, 1)]:
        along, across = (cx, cy) if horizontal else (cy, cx)
        candidates = []
        for transverse in range(math.ceil(across-.85*radius), math.floor(across+.85*radius)+1):
            offset = transverse-across
            rim = along+sign*math.sqrt(radius*radius-offset*offset)
            start = math.ceil(rim) if sign > 0 else math.floor(rim)
            red_run = []
            green_run = []
            seam = []
            for distance in range(math.ceil(2.5*radius)+1):
                longitudinal = start+sign*distance
                x, y = (longitudinal, transverse) if horizontal else (transverse, longitudinal)
                if not (0 <= x < width and 0 <= y < height):
                    break
                if red[y, x] and not green_run and not seam:
                    red_run.append((x, y))
                elif green[y, x] and red_run:
                    green_run.append((x, y))
                    if len(green_run) >= 3:
                        break
                elif mixed[y, x] and red_run and not green_run and not seam:
                    seam.append((x, y))
                else:
                    break
            if len(red_run) >= max(3, math.ceil(.15*radius)) and len(green_run) >= 3:
                # Midpoint of actual adjacent red/green source pixels, not a
                # coordinate synthesized from a library or enclosure radius.
                endpoint = [(a+b)/2 for a, b in zip(red_run[-1], green_run[0])]
                candidates.append(dict(transverse=transverse, endpoint=endpoint,
                                       red_pixels=len(red_run), green_pixels=len(green_run),
                                       mixed_seam_pixels=seam))
        groups = []
        for candidate in candidates:
            if not groups or candidate['transverse'] > groups[-1][-1]['transverse']+1:
                groups.append([])
            groups[-1].append(candidate)
        for group in groups:
            positions = np.array([c['endpoint'] for c in group])
            # Several parallel scanlines must describe the same transition;
            # a thick junction changing their extent is not a unique endpoint.
            longitudinal = positions[:, 0 if horizontal else 1]
            if float(np.ptp(longitudinal)) > 2:
                continue
            contacts.append(dict(side=side, position=np.median(positions, axis=0).tolist(),
                                 source_scanlines=group, number=None, name=None))
    return dict(contacts=contacts, pin_identities_resolved=False,
                electrical_contacts_authorized=False, topology_changes=False,
                evidence='contiguous_original_red_to_green_pixels')
