"""Conductor-colour evidence from verified visible terminal ownership, not filenames."""
import math

import numpy as np

from .segment import background_colour, ink_mask
from .vision import _orientation_segments
from .wire import diagonal_segments


def observe_owned_conductor_ink(rgb, detections, *, min_length=45, max_thickness=5,
                                ink_threshold=60.0):
    """Return (raw subset mask, report), or abstain without changing the ink mask.

    Conservative experimental route: only image-read interior dual-row devices
    authorize votes. All observed outgoing colours must agree. Dark/paper,
    neutral outgoing conductors and possible bus entries remain unsupported.
    No gap is closed and no net or component is created here.
    """
    report = dict(accepted=False, reason=None, voters=[], channel=None)

    def reject(reason):
        return None, dict(report, reason=reason)

    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
            rgb.ndim != 3 or rgb.shape[2] != 3):
        return reject('unsupported_image')
    if type(min_length) is not int or min_length < 8 or type(max_thickness) is not int or max_thickness < 1:
        return reject('unsupported_geometry_parameters')
    if (type(ink_threshold) not in (int,float) or not math.isfinite(ink_threshold) or
            not 0 <= ink_threshold <= 255):
        return reject('unsupported_ink_threshold')
    if np.min(background_colour(rgb)) < 200:
        return reject('unsupported_background')
    owned = [d for d in detections if d.get('interior_dualrow_image_evidence') is True]
    if not owned or len(owned) > 8 or sum(len(d.get('pins', [])) for d in owned) > 160:
        return reject('no_bounded_verified_terminal_array')
    p = rgb.astype(np.int16)
    colours = [(p[:, :, i] > np.max(p[:, :, [j for j in range(3) if j != i]], axis=2)+25)
               & (p[:, :, i] > 90) for i in range(3)]
    dark = p.max(axis=2) < 100
    try:
        for device in owned:
            a, b, c, d = device['bbox']
            for pin in device['pins']:
                x, y = pin['point']
                if not all(math.isfinite(v) for v in (a,b,c,d,x,y)) or not b < y < d:
                    return reject('invalid_terminal')
                direction = -1 if x < a else 1 if x > c else 0
                if not direction:
                    return reject('unsupported_terminal_bank')
                yy = round(y)
                roles, neutral = [], []
                for step in range(1, 9):
                    xx = round(x)+direction*step
                    if not 1 <= xx < rgb.shape[1]-1 or not 1 <= yy < rgb.shape[0]-1:
                        return reject('truncated_outgoing_trace')
                    band = (slice(yy-1, yy+2), xx)
                    roles.append(tuple(i for i, mask in enumerate(colours) if mask[band].any()))
                    neutral.append(bool(dark[band].any()))
                if not any(roles):
                    if all(neutral):
                        return reject('neutral_outgoing_conductor')
                    continue
                if any(len(role) != 1 for role in roles) or len(set(roles)) != 1:
                    return reject('discontinuous_or_mixed_outgoing_colour')
                report['voters'].append(dict(component=device['designator'], number=pin['number'],
                    point=[x,y], side='left' if direction < 0 else 'right', channel=roles[0][0]))
    except (KeyError, TypeError, ValueError, IndexError):
        return reject('malformed_owned_terminal_evidence')
    votes = report['voters']
    if (len(votes) < 6 or any(sum(v['side'] == side for v in votes) < 3 for side in ('left','right'))):
        return reject('insufficient_independent_terminal_votes')
    if len({v['channel'] for v in votes}) != 1:
        return reject('multiple_conductor_colours')
    channel = votes[0]['channel']
    colour = colours[channel].astype(np.uint8)
    # A thick line or short diagonal could be a bus/entry. Do not reinterpret it.
    for horizontal in (True, False):
        _, widths = _orientation_segments(colour, horizontal, min_length)
        if any(width > max_thickness for width in widths):
            return reject('possible_thick_bus_or_unsupported_stroke')
    if diagonal_segments(colour, 8, max_thickness):
        return reject('possible_bus_entry_or_diagonal')
    mask = ((colours[channel] | dark) & ink_mask(rgb,ink_threshold).astype(bool)).astype(np.uint8)
    return mask, dict(report, accepted=True, channel=channel,
                      foreground_pixels=int(mask.sum()), creates_network=False)


def recover_with_owned_conductor_ink(detections, rgb, ocr, *, min_length=45, max_thickness=5,
                                     ink_threshold=60.0):
    """Withhold new connector additions if their conductor-role route abstains."""
    import copy
    from .interior_dualrow_recovery import recover_interior_dualrow_connectors

    after, recovery = recover_interior_dualrow_connectors(detections, rgb, ocr)
    mask, evidence = observe_owned_conductor_ink(rgb, after, min_length=min_length,
                                                max_thickness=max_thickness,
                                                ink_threshold=ink_threshold)
    if mask is None:
        recovery = dict(recovery, withheld_after_conductor_abstention=list(recovery['added']), added=[])
        return copy.deepcopy(detections), recovery, None, evidence
    return after, recovery, mask, evidence
