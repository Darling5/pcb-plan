"""Read-only KiCad-style outlined amber port geometry; no component/network creation."""
import cv2
import numpy as np


def classify_port_outline(rgb, candidate):
    a, b, c, d = candidate['bbox']
    if not 0 <= a < c <= rgb.shape[1] or not 0 <= b < d <= rgb.shape[0]:
        return dict(type=None, reason='invalid_bounds')
    pixels = rgb[b:d, a:c].astype(np.int16)
    amber = ((pixels[:, :, 0] > pixels[:, :, 2]+25) &
             (pixels[:, :, 1] > pixels[:, :, 2]+25) & (pixels.min(axis=2) < 180))
    contours, _ = cv2.findContours(amber.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return dict(type=None, reason='nonunique_outline')
    contour = contours[0]
    hull = cv2.convexHull(contour)
    if cv2.contourArea(hull) < 8 or cv2.contourArea(contour) < .9*cv2.contourArea(hull):
        return dict(type=None, reason='nonconvex_or_small_outline')
    poly = cv2.approxPolyDP(hull, .035*cv2.arcLength(contour, True), True)[:, 0, :]
    if not 5 <= len(poly) <= 7:
        return dict(type=None, reason='unsupported_polygon')
    return classify_port_polygon(poly,candidate['contact']['side'])


def classify_port_polygon(poly,side):
    """Classify an already observed convex face independently of ink color."""
    poly=np.asarray(poly)
    if (poly.ndim!=2 or poly.shape[1]!=2 or not 5<=len(poly)<=7 or not np.isfinite(poly).all()
            or cv2.contourArea(poly.astype(np.float32))<8
            or not cv2.isContourConvex(poly.astype(np.float32))):
        return dict(type=None,reason='unsupported_polygon')
    if side not in {'left', 'right', 'top', 'bottom'}:
        return dict(type=None, reason='unsupported_contact')
    axis = 0 if side in {'left', 'right'} else 1
    sign = -1 if side in {'left', 'top'} else 1
    along, across = poly[:, axis]*sign, poly[:, 1-axis]
    extent = float(np.ptp(across))
    near = float(np.ptp(across[along >= along.max()-1]))
    far = float(np.ptp(across[along <= along.min()+1]))
    pointed = lambda span: span <= max(2, .25*extent)
    flat = lambda span: span >= .6*extent
    kind = ('net_input' if pointed(near) and flat(far) else
            'net_output' if flat(near) and pointed(far) else
            'net_bidirection' if pointed(near) and pointed(far) else None)
    # Rasterization can tilt a flat end beyond the one-pixel extreme band.
    # Require a long transverse polygon edge close to the relevant end.
    depth = float(np.ptp(along))
    near_face = far_face = False
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if (abs(along[i] - along[j]) <= .25*extent and
                abs(across[i] - across[j]) >= .6*extent):
            middle = float(along[i] + along[j]) / 2
            near_face |= middle >= along.max() - .25*depth
            far_face |= middle <= along.min() + .25*depth
    if near_face or far_face:
        kind = ('net_output' if near_face and not far_face else
                'net_input' if far_face and not near_face else None)
    return dict(type=kind, reason='observed_outline' if kind else 'ambiguous_end_shapes',
                vertices=poly.tolist(), contact_end_span=near, far_end_span=far,
                contact_flat_face=bool(near_face), far_flat_face=bool(far_face),
                transverse_extent=extent, creates_component=False, network_authority=False)
