"""Image-only hollow diode evidence; does not authorize topology changes."""
import cv2
import numpy as np

from .power import _red_mask


def short_ink_transition(rgb, first, last):
    """A maximum four-pixel transition needs undilated dark ink throughout."""
    distance = float(np.linalg.norm(np.array(first) - last))
    if distance > 4:
        return False
    height, width = rgb.shape[:2]
    steps = max(2, int(np.ceil(distance)) + 1)
    for x, y in zip(np.linspace(first[0], last[0], steps),
                    np.linspace(first[1], last[1], steps)):
        x, y = round(x), round(y)
        if not (0 <= x < width and 0 <= y < height) or int(rgb[y, x].max()) >= 180:
            return False
    return True


def hollow_led_body(rgb, cluster_bbox, *, owned_center, measure_stem_axis=False,
                    junction_terminal_contacts=False):
    if not isinstance(measure_stem_axis, bool):
        raise ValueError('Measured stem axis mode must be boolean')
    if type(junction_terminal_contacts) is not bool:
        raise ValueError('Junction terminal observation mode must be boolean')
    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    height, width = red.shape
    left, top = max(0, int(cluster_bbox[0])), max(0, int(cluster_bbox[1]))
    right, bottom = min(width, int(cluster_bbox[2])), min(height, int(cluster_bbox[3]))
    if right <= left or bottom <= top:
        return None
    crop = red[top:bottom, left:right].astype(np.uint8)
    contours, hierarchy = cv2.findContours(crop, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    choices = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] < 0 or cv2.contourArea(contour) < 20:
            continue
        vertices = cv2.approxPolyDP(contour, .04 * cv2.arcLength(contour, True), True)
        if len(vertices) != 3:
            continue
        points = vertices[:, 0, :].astype(float)
        for rotation in range(4):
            # Canonical triangle points upward; rotate coordinates, not masks.
            def forward(p):
                x, y = p
                return ((x, y), (y, -x), (-x, -y), (-y, x))[rotation]

            def backward(u, v):
                x, y = ((u, v), (-v, u), (-u, -v), (v, -u))[rotation]
                return [float(left + x), float(top + y)]

            q = sorted((forward(p) for p in points), key=lambda p: p[1])
            tip, first, last = q
            span, depth = abs(first[0] - last[0]), (first[1] + last[1]) / 2 - tip[1]
            axis = (first[0] + last[0]) / 2
            if (not 8 <= span <= 80 or not 6 <= depth <= 80 or
                    abs(first[1] - last[1]) > 2 or abs(tip[0] - axis) > 2):
                continue

            def hit(mask, u, v):
                x, y = map(round, backward(u, v))
                return 0 <= x < width and 0 <= y < height and bool(mask[y, x])

            columns = np.linspace(min(first[0], last[0]), max(first[0], last[0]), round(span) + 1)
            bars = [v for v in range(round(tip[1]) - 6, round(tip[1]) + 1)
                    if sum(hit(red, u, v) for u in columns) >= .8 * len(columns)]
            if not bars or max(bars) - min(bars) > 3:
                continue
            base = round(max(first[1], last[1]))
            owner_u, owner_v = forward([owned_center[0] - left, owned_center[1] - top])
            if not (min(first[0], last[0]) - 2 <= owner_u <= max(first[0], last[0]) + 2
                    and min(bars) - 2 <= owner_v <= base + 2):
                continue
            corners = [backward(u, v) for u in (min(first[0], last[0]) - 1,
                                                 max(first[0], last[0]) + 1)
                       for v in (min(bars), base + 1)]
            a, b = [int(min(p[axis] for p in corners)) for axis in (0, 1)]
            c, d = [int(max(p[axis] for p in corners)) + 1 for axis in (0, 1)]
            if green[max(0, b):min(height, d), max(0, a):min(width, c)].any():
                continue
            terminals = []
            for start, direction in ((min(bars) - 1, -1), (base + 1, 1)):
                end = None
                for step in range(round(3 * max(span, depth))):
                    v = start + direction * step
                    if not any(hit(red, axis + d, v) for d in (-1, 0, 1)):
                        break
                    end = v
                else:
                    end = None
                if end is None or abs(end - start) < 3:
                    break
                if junction_terminal_contacts and not measure_stem_axis:
                    from .junction_terminal_evidence import observe_junction_terminal
                    body_point=backward(axis,min(bars) if direction<0 else base)
                    proof=observe_junction_terminal(rgb,body_point,backward(axis,end))
                    if proof['accepted']:
                        terminals.append(dict(point=proof['point'],body_point=body_point,
                            lead_pixels=int(np.ceil(np.linalg.norm(np.array(body_point)-proof['point']))),
                            junction_terminal_evidence=proof))
                        continue
                contact_axis = axis
                if measure_stem_axis:
                    centres = []
                    for step in range(3, int(abs(end-start)) + 1):
                        row = start + direction * step
                        hits = [u for u in range(int(np.floor(axis))-4, int(np.ceil(axis))+5)
                                if hit(red, u, row)]
                        if (not 1 <= len(hits) <= 5 or any(b-a != 1 for a,b in zip(hits,hits[1:]))
                                or abs(float(np.median(hits))-axis) > 2):
                            centres = []
                            break
                        centres.append(float(np.median(hits)))
                    if not centres:
                        break
                    contact_axis = float(np.median(centres))
                    if max(abs(value-contact_axis) for value in centres) > 1:
                        break
                if not any(hit(green, contact_axis + d, end + direction * offset)
                           for d in (-1, 0, 1) for offset in (1, 2, 3)):
                    break
                terminals.append({"point": backward(contact_axis, end),
                                  "body_point": backward(contact_axis, min(bars) if direction < 0 else base),
                                  "lead_pixels": abs(end - start) + 1})
            if len(terminals) != 2:
                continue
            choices.append({"kind": "hollow_led_evidence", "coordinate_system": "image_top_left",
                            "rotation": rotation, "body_bbox": [a, b, c, d],
                            "pins": {"pin_1": {"pinname": "K", **terminals[0]},
                                     "pin_2": {"pinname": "A", **terminals[1]}}})
    return choices[0] if len(choices) == 1 else None
