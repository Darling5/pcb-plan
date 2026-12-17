"""Separate two overlapping horizontal LEDs when their leads remain visible."""
from __future__ import annotations

import re
import math

import numpy as np

from .power import _red_mask


def visible_led_body(rgb, cluster_bbox, *, allow_terminal_hooks=False):
    """Measure one filled LED body and red lead ends in an assigned cluster.

    Returns image evidence only. Terminal contact and symbol ownership still
    require caller review before changing perception or network membership.
    """
    import cv2

    if not isinstance(allow_terminal_hooks, bool):
        raise ValueError('Terminal hook evidence mode must be boolean')

    height, width = rgb.shape[:2]
    left, top = max(0, int(np.floor(cluster_bbox[0]))), max(0, int(np.floor(cluster_bbox[1])))
    right, bottom = min(width, int(np.ceil(cluster_bbox[2]))), min(height, int(np.ceil(cluster_bbox[3])))
    if right <= left or bottom <= top:
        return None
    red = _red_mask(rgb)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        red[top:bottom, left:right].astype(np.uint8), connectivity=8)
    choices = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if min(w, h) < 8 or area < 32:
            continue
        component = labels[y:y + h, x:x + w] == index
        for rotation in range(4):
            view = np.rot90(component, rotation)
            counts = view.sum(axis=1)
            bands = []
            for row in np.flatnonzero(counts >= .6 * view.shape[1]):
                if bands and row == bands[-1][-1] + 1:
                    bands[-1].append(int(row))
                else:
                    bands.append([int(row)])
            if len(bands) != 2:
                continue
            bar, base = bands
            if len(bar) > max(3, .2 * view.shape[1]) or len(base) <= len(bar):
                continue
            triangle = view[bar[-1] + 1:base[-1] + 1]
            bar_columns = np.flatnonzero(view[bar].any(axis=0))
            axis = float((bar_columns[0] + bar_columns[-1]) / 2)
            hook_pixels = []
            core_columns = []
            if allow_terminal_hooks:
                central = np.zeros_like(triangle)
                valid = True
                hook_depth = max(2, math.ceil(.25*len(triangle)))
                hook_width = max(2, math.ceil(.25*len(bar_columns)))
                for row_index, row in enumerate(triangle):
                    columns = np.flatnonzero(row)
                    runs = np.split(columns, np.where(np.diff(columns) > 1)[0]+1)
                    middle = [run for run in runs if len(run) and run[0] <= axis <= run[-1]]
                    if len(middle) != 1:
                        valid = False
                        break
                    run = middle[0]
                    central[row_index, run] = True
                    core_columns.extend(map(int, run))
                    extras = np.flatnonzero(row & ~central[row_index])
                    if any(row_index >= hook_depth or min(abs(u-bar_columns[0]), abs(u-bar_columns[-1])) > hook_width
                           for u in extras):
                        valid = False
                        break
                    hook_pixels.extend((int(u), bar[-1]+1+row_index) for u in extras)
                if not valid:
                    continue
                # Only short edge hooks may leave the bar; axial leads stay narrow.
                for v in [*range(bar[0]), *range(base[-1]+1, view.shape[0])]:
                    extras = [int(u) for u in np.flatnonzero(view[v]) if abs(u-axis) > 1.5]
                    if any(not 0 < bar[0]-v <= hook_depth
                           or min(abs(u-bar_columns[0]), abs(u-bar_columns[-1])) > hook_width for u in extras):
                        valid = False
                        break
                    hook_pixels.extend((u, v) for u in extras)
                if not valid:
                    continue
                triangle = central
            profile = triangle.sum(axis=1)
            if (len(profile) < 4 or not profile.all() or profile[0] > .4 * view.shape[1]
                    or profile[-1] < .75 * view.shape[1]
                    or (np.diff(profile.astype(float)) < -2).any()):
                continue
            if any((row.sum() / (np.flatnonzero(row)[-1] - np.flatnonzero(row)[0] + 1) < .75
                    or abs(np.flatnonzero(row).mean() - axis) > max(2, .1 * view.shape[1]))
                   for row in triangle):
                continue

            def image_point(u, v):
                xx, yy = ((u, v) if rotation == 0 else (w - 1 - v, u) if rotation == 1 else
                          (w - 1 - u, h - 1 - v) if rotation == 2 else (v, h - 1 - u))
                return [float(left + x + xx), float(top + y + yy)]

            def row_support(v, columns):
                points = [image_point(u, v) for u in columns]
                if any(not (0 <= round(px) < width and 0 <= round(py) < height) for px, py in points):
                    return None
                return [bool(red[round(py), round(px)]) for px, py in points]

            columns = range(int(bar_columns[0]), int(bar_columns[-1]) + 1)
            outside = [row_support(v, columns) for v in
                       (bar[0] - 1, bar[0] - 2, base[-1] + 1, base[-1] + 2)]
            if allow_terminal_hooks:
                hooks = set(hook_pixels)
                outside = [None if support is None else
                           [value and (u, v) not in hooks for u, value in zip(columns, support)]
                           for v, support in zip((bar[0]-1, bar[0]-2, base[-1]+1, base[-1]+2), outside)]
            if any(s is None or sum(s) > max(3, .3 * len(bar_columns)) for s in outside):
                continue
            terminals = []
            for start, direction in ((bar[0] - 1, -1), (base[-1] + 1, 1)):
                last = None
                limit = 3 * (base[-1] - bar[0] + 1)
                for step in range(limit):
                    v = start + direction * step
                    lead_columns = (range(math.floor(axis)-1, math.ceil(axis)+2)
                                    if allow_terminal_hooks else (axis-1, axis, axis+1))
                    support = row_support(v, lead_columns)
                    if support is None or not any(support):
                        if support is None:
                            last = None
                        break
                    last = (v, step + 1)
                else:
                    last = None
                if last is None or last[1] < 3:
                    break
                terminals.append({"point": image_point(axis, last[0]), "lead_pixels": last[1],
                                  "body_point": image_point(axis, bar[0] if direction < 0 else base[-1])})
            if len(terminals) != 2:
                continue
            bounds_u = [int(bar_columns[0]), int(bar_columns[-1])]
            bounds_v = [bar[0], base[-1]]
            if allow_terminal_hooks:
                bounds_u += core_columns+[u for u, _ in hook_pixels]
                bounds_v += [v for _, v in hook_pixels]
            corners = [image_point(u, v) for u in (min(bounds_u), max(bounds_u))
                       for v in (min(bounds_v), max(bounds_v))]
            body_bbox = [int(min(p[0] for p in corners)), int(min(p[1] for p in corners)),
                         int(max(p[0] for p in corners)) + 1, int(max(p[1] for p in corners)) + 1]
            a, b, c, d = body_bbox
            pixels = rgb[b:d, a:c].astype(np.int16)
            if ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
                    (pixels[:, :, 1] > pixels[:, :, 2] + 25)).any():
                continue
            evidence = {"body_bbox": body_bbox, "rotation": rotation,
                            "pins": {"pin_1": {"pinname": "K", **terminals[0]},
                                     "pin_2": {"pinname": "A", **terminals[1]}},
                            "coordinate_system": "image_top_left", "kind": "filled_led_evidence"}
            if allow_terminal_hooks:
                evidence['terminal_hooks'] = [image_point(u, v) for u, v in hook_pixels]
                evidence['kind'] = 'filled_diode_terminal_hook_evidence'
            choices.append(evidence)
    if choices:
        return choices[0] if len(choices) == 1 else None
    from .filled_led_core import paired_stem_filled_core
    return paired_stem_filled_core(rgb, cluster_bbox)


def plan_owned_led_contacts(rgb, detections, junctions, *, allow_hollow=False,
                            measured_hollow_axis=False):
    """Plan, but do not mutate, owned LED geometry and reviewed terminal contacts."""
    from .short_wire_review import raw_colour_connected
    from .topology import project

    if not isinstance(measured_hollow_axis, bool) or measured_hollow_axis and not allow_hollow:
        raise ValueError('Measured hollow axis requires hollow LED observation')

    red = _red_mask(rgb)
    pixels = rgb.astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 25) &
             (pixels[:, :, 1] > pixels[:, :, 2] + 25))
    barriers = [j["point"] if isinstance(j["point"], list) else
                [j["point"]["x"], j["point"]["y"]]
                for j in junctions if j.get("connected") is False]
    known = [(item["designator"], str(pin["number"]), list(pin["point"]))
             for item in detections for pin in item.get("pins", [])]
    updates, rejected = [], []
    for item in detections:
        cid = item["designator"]
        if (item.get("type") != "led" or not item.get("image_cluster") or item.get("parallel_led_recovered")
                or len(item.get("pins", [])) != 2
                or {str(p["number"]) for p in item["pins"]} != {"1", "2"}):
            continue
        cluster=item['image_cluster']
        cluster_source='assigned_cluster'
        model = visible_led_body(rgb, cluster["bbox"])
        if model is None and allow_hollow:
            from .hollow_led_geometry import hollow_led_body
            model = hollow_led_body(rgb, item["image_cluster"]["bbox"],
                                    owned_center=item["centre"], measure_stem_axis=measured_hollow_axis)
        if model is None:
            from .owned_led_alternatives import owned_led_alternative
            alternative=owned_led_alternative(rgb,item,red)
            if alternative is not None:
                model,cluster=alternative['model'],alternative['cluster']
                cluster_source='measured_shape_alternative'
        if model is None:
            continue
        a, b, c, d = model["body_bbox"]
        if any(other["designator"] != cid and
               min(c, other["bbox"][2]) > max(a, other["bbox"][0]) and
               min(d, other["bbox"][3]) > max(b, other["bbox"][1]) for other in detections):
            rejected.append({"component": cid, "reason": "body_owned_by_other_component"})
            continue
        regions, connectors, proofs = [list(model["body_bbox"])], [], []
        reason = None
        for number, pin in model["pins"].items():
            point, body = pin["point"], pin["body_point"]
            others = [(owner, key, p) for owner, key, p in known if owner != cid]
            if any(math.dist(point, q) <= 2 for q in barriers):
                reason = "explicit_disconnection"
                break
            close = [(owner, key, p) for owner, key, p in others if math.dist(point, p) <= 2]
            if close:
                endpoints = [point, close[0][2]]
                supported = all(0 <= round(p[1]) < red.shape[0] and 0 <= round(p[0]) < red.shape[1]
                                and (red[round(p[1]), round(p[0])] or green[round(p[1]), round(p[0])])
                                for p in endpoints)
                if len(close) != 1 or not supported or not raw_colour_connected(red, green, endpoints):
                    reason = "ambiguous_or_unsupported_pin_contact"
                    break
                connector = [list(point), list(close[0][2])]
                if any(project(q, connector)[0] <= 2 for q in barriers):
                    reason = "explicit_disconnection"
                    break
                if math.dist(*connector) > 1e-7:
                    connectors.append(connector)
                proofs.append({"pin": number, "kind": "visible_pin_contact",
                               "target": [close[0][0], close[0][1]]})
            else:
                length = math.dist(point, body)
                dx, dy = (point[0] - body[0]) / length, (point[1] - body[1]) / length
                found = []
                for step in (1, 2, 3):
                    for across in (-1, 0, 1):
                        x = round(point[0] + step * dx - across * dy)
                        y = round(point[1] + step * dy + across * dx)
                        connected = False
                        if 0 <= y < green.shape[0] and 0 <= x < green.shape[1] and green[y, x]:
                            connected = raw_colour_connected(red, green, [point, [x, y]])
                            if not connected:
                                # A dark antialiased colour transition at a
                                # measured terminal is independent of whether
                                # the validated diode core is filled or hollow.
                                from .hollow_led_geometry import short_ink_transition
                                connected = short_ink_transition(rgb, point, [x, y])
                        if connected:
                            found.append([x, y])
                if not found:
                    reason = "unreviewed_lead_end"
                    break
                proofs.append({"pin": number, "kind": "green_transition", "point": found[0]})
            dx = 0 if point[0] == body[0] else (1 if body[0] > point[0] else -1)
            dy = 0 if point[1] == body[1] else (1 if body[1] > point[1] else -1)
            inner = [point[0] + dx, point[1] + dy]
            if dx:
                region = [math.floor(min(inner[0], body[0])), math.floor(point[1]) - 2,
                          math.ceil(max(inner[0], body[0])) + 1, math.ceil(point[1]) + 3]
            else:
                region = [math.floor(point[0]) - 2, math.floor(min(inner[1], body[1])),
                          math.ceil(point[0]) + 3, math.ceil(max(inner[1], body[1])) + 1]
            x1, y1, x2, y2 = region
            if (green[max(0, y1):y2, max(0, x1):x2].any() or
                    any(x1 <= p[0] < x2 and y1 <= p[1] < y2 for _, _, p in others)):
                reason = "lead_has_other_contact"
                break
            regions.append(region)
        if reason:
            rejected.append({"component": cid, "reason": reason})
            continue
        updates.append({"component": cid, "evidence": model, "regions": regions,
                        "connectors": connectors, "contacts": proofs,
                        "output_bbox": list(model.get("symbol_bbox", cluster['bbox'])),
                        'image_cluster':dict(cluster),'cluster_source':cluster_source})
    conflicts=set()
    for i,first in enumerate(updates):
        a,b,c,d=first['evidence']['body_bbox'];area=(c-a)*(d-b)
        for j,second in enumerate(updates[i+1:],i+1):
            x,y,z,w=second['evidence']['body_bbox'];intersection=max(0,min(c,z)-max(a,x))*max(0,min(d,w)-max(b,y))
            if intersection>.5*min(area,(z-x)*(w-y)):conflicts.update((i,j))
    for index in sorted(conflicts):
        rejected.append(dict(component=updates[index]['component'],reason='competing_owned_led_body'))
    updates=[row for index,row in enumerate(updates) if index not in conflicts]
    return {"updates": updates, "rejected": rejected}


def _bands(values, threshold):
    indices = np.flatnonzero(values >= threshold)
    groups = []
    for index in indices:
        if groups and index == groups[-1][-1] + 1:
            groups[-1].append(int(index))
        else:
            groups.append([int(index)])
    return [(group[0] + group[-1]) / 2 for group in groups]


def recover_parallel_leds(rgb, texts, detections):
    red = _red_mask(rgb)
    height, width = red.shape
    for item in list(detections):
        if item.get("type") != "led" or item.get("orientation") != "v":
            continue
        cx, cy = item["centre"]
        labels = [text for text in texts
                  if re.fullmatch(r"LED[0-9]+[A-Za-z]?", text.get("text", ""), re.I)
                  and abs((text["bbox"][0] + text["bbox"][2]) / 2 - cx) < 60
                  and abs((text["bbox"][1] + text["bbox"][3]) / 2 - cy) < 90]
        if len(labels) != 2 or item["designator"] not in {t["text"] for t in labels}:
            continue
        labels.sort(key=lambda text: text["bbox"][1])

        x1, x2 = max(0, round(cx - 40)), min(width, round(cx + 40))
        y1, y2 = max(0, round(cy - 35)), min(height, round(cy + 35))
        if x2 - x1 < 70 or y2 - y1 < 60:
            continue
        rows = [y1 + offset for offset in _bands(red[y1:y2, x1:x2].sum(axis=1),
                                                  0.70 * (x2 - x1))]
        if len(rows) != 2 or not 15 <= rows[1] - rows[0] <= 30:
            continue
        if not (labels[0]["bbox"][3] < rows[0]
                and labels[1]["bbox"][1] > rows[1]):
            continue

        x1, x2 = max(0, round(cx - 20)), min(width, round(cx + 20))
        y1, y2 = max(0, round(rows[0] - 20)), min(height, round(rows[1] + 21))
        bars = [x1 + offset for offset in _bands(red[y1:y2, x1:x2].sum(axis=0),
                                                  0.68 * (y2 - y1))]
        if len(bars) != 2 or not 15 <= bars[1] - bars[0] <= 30:
            continue
        left, right = bars
        middle = (left + right) / 2
        if abs(middle - cx) > 6:
            continue
        span = right - left
        detections.remove(item)
        for label, row in zip(labels, rows):
            detections.append({
                "designator": label["text"], "type": "led",
                "bbox": [left - 1, row - span / 2, right + 2, row + span / 2],
                "output_bbox": [left - span, row - 1.75 * span,
                                right + 1, row + 0.8 * span],
                "centre": [middle, row], "orientation": "h",
                "parallel_led_recovered": True,
                "text_anchor": label, "name": item.get("name"),
                "value": item.get("value"), "score": float(label.get("score", 0)),
                "pins": [
                    {"number": "1", "name": "A", "point": (middle + 2 * span, row)},
                    {"number": "2", "name": "K", "point": (middle - 2 * span, row)},
                ],
            })
        break
    return detections


def overlapping_led_boxes(detections, min_extent):
    recovered = [item["bbox"] for item in detections
                 if item.get("parallel_led_recovered")]
    if len(recovered) != 2:
        return []
    box = [min(b[0] for b in recovered), min(b[1] for b in recovered) - 6,
           max(b[2] for b in recovered), max(b[3] for b in recovered) + 6]
    return [box] if max(box[2] - box[0], box[3] - box[1]) >= min_extent else []


def recover_vertical_leds(rgb, texts, detections):
    """Anchor upright LED bodies to paired red bars beside their OCR labels."""
    import cv2

    from .segment import cathode_sign, synthesize_passive_pins

    red = _red_mask(rgb).astype(np.uint8)
    height, width = red.shape
    by_name = {item["designator"]: item for item in detections}
    for text in texts:
        label = text["text"].strip().upper()
        if not re.fullmatch(r"LED[0-9]+[A-Za-z]?", label):
            continue
        tx1, ty1, tx2, ty2 = text["bbox"]
        cx, cy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
        if any(item["type"] == "box" and
               item["bbox"][0] <= cx <= item["bbox"][2] and
               item["bbox"][1] <= cy <= item["bbox"][3] for item in detections):
            continue
        x1, x2 = max(0, int(tx1 - 80)), min(width, int(tx1 + 10))
        y1, y2 = max(0, int(ty1 - 40)), min(height, int(ty2 + 10))
        if x2 <= x1 or y2 <= y1:
            continue
        opened = cv2.morphologyEx(red[y1:y2, x1:x2], cv2.MORPH_OPEN,
                                  np.ones((1, 18), dtype=np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
        bars = []
        for index in range(1, count):
            bx, by, bw, bh, _ = map(int, stats[index])
            bx, by = bx + x1, by + y1
            if 20 <= bw <= 36 and 1 <= bh <= 5 and bx + bw / 2 < tx1:
                bars.append((bx, by, bx + bw, by + bh))
        pairs = []
        for upper in bars:
            for lower in bars:
                gap = (lower[1] + lower[3] - upper[1] - upper[3]) / 2
                if not (14 <= gap <= 28):
                    continue
                ux = (upper[0] + upper[2]) / 2
                lx = (lower[0] + lower[2]) / 2
                if abs(ux - lx) > 3 or abs((upper[2] - upper[0]) - (lower[2] - lower[0])) > 5:
                    continue
                body_x = (ux + lx) / 2
                cost = abs(tx1 - body_x - 20) + abs(ty1 - lower[1])
                pairs.append((cost, upper, lower))
        if not pairs:
            continue
        _, upper, lower = min(pairs)
        bx1 = min(upper[0], lower[0])
        bx2 = max(upper[2], lower[2])
        body_x = (bx1 + bx2) / 2
        body_y = (upper[1] + lower[3]) / 2
        sign = cathode_sign(red, (body_x, body_y), "v")
        pins = synthesize_passive_pins((body_x, body_y), "v", "led",
                                       offset=lower[1] + lower[3] - upper[1] - upper[3],
                                       cathode_sign=sign or None)
        item = by_name.get(label)
        if item is None:
            item = {"designator": label, "type": "led"}
            detections.append(item)
            by_name[label] = item
        elif item["type"] != "led" or item.get("parallel_led_recovered"):
            continue
        item.update({
            "bbox": [float(bx1), float(upper[1]), float(bx2), float(lower[3])],
            "output_bbox": [float(bx1 - 10), float(upper[1] - 8),
                            float(bx2 + 10), float(lower[3] + 8)],
            "centre": [body_x, body_y], "orientation": "v", "text_anchor": text,
            "pins": pins, "score": float(text.get("score", 0.0)),
        })
