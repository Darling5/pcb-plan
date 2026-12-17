"""Observed closed triangular interiors; no type or connectivity authority."""
import math

import cv2
import numpy as np

from .power import _red_mask
from .hollow_led_geometry import short_ink_transition


def find_triangle_enclosures(rgb):
    mask = _red_mask(rgb).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    result = []
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] < 0:
            continue
        area = float(cv2.contourArea(contour))
        if not 200 <= area <= 100000:
            continue
        polygon = cv2.approxPolyDP(contour, .025*cv2.arcLength(contour, True), True)
        if len(polygon) != 3 or not cv2.isContourConvex(polygon):
            continue
        polygon_area = float(cv2.contourArea(polygon))
        if not polygon_area or not .9 <= area/polygon_area <= 1.1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (16 <= min(w, h) and max(w, h) <= 600 and .3 <= w/h <= 3.3 and
                2 <= x and 2 <= y and x+w < mask.shape[1]-2 and y+h < mask.shape[0]-2):
            continue
        points = polygon[:, 0, :].astype(float)
        angles = []
        for j in range(3):
            a, b = points[(j+1) % 3]-points[j], points[(j+2) % 3]-points[j]
            cosine = float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))
            angles.append(math.degrees(math.acos(max(-1, min(1, cosine)))))
        if min(angles) < 20 or max(angles) > 140:
            continue
        result.append(dict(kind='closed_red_triangle_interior', interior_bbox=[x, y, x+w, y+h],
                           polygon=points.tolist(), centre=points.mean(axis=0).tolist(),
                           outline_closed=True, type_resolved=False, topology_authority=False))
    return result


def measure_triangle_model(rgb, enclosure, *, outline_only=False):
    """Fit observed border ink and require two complete axial red/green leads."""
    polygon = np.asarray(enclosure['polygon'], dtype=float)
    red = _red_mask(rgb)
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    x1, y1 = np.maximum(0, np.floor(polygon.min(axis=0)-12)).astype(int)
    x2, y2 = np.minimum([rgb.shape[1], rgb.shape[0]], np.ceil(polygon.max(axis=0)+13)).astype(int)
    yy, xx = np.nonzero(red[y1:y2, x1:x2])
    pixels = np.column_stack((xx+x1, yy+y1)).astype(float)
    _, labels = cv2.connectedComponents(red.astype(np.uint8), connectivity=8)
    border_components = set()
    centre = polygon.mean(axis=0)
    lines = []
    for first, last in zip(polygon, np.roll(polygon, -1, axis=0)):
        vector = last-first
        length = float(np.linalg.norm(vector))
        if length < 16:
            return None
        unit = vector/length
        delta = pixels-first
        along = delta @ unit
        across = np.abs(delta[:, 0]*unit[1]-delta[:, 1]*unit[0])
        samples = pixels[(along >= .1*length) & (along <= .9*length) & (across <= 4)]
        if len(samples) < 16:
            return None
        border_components.update(int(labels[round(q[1]), round(q[0])]) for q in samples)
        fit = cv2.fitLine(samples.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).reshape(-1)
        direction, anchor = fit[:2].astype(float), fit[2:].astype(float)
        if abs(float(np.dot(direction, unit))) < math.cos(math.radians(5)):
            return None
        normal = np.array([-direction[1], direction[0]])
        if np.dot(centre-anchor, normal) > 0:
            normal = -normal
        distances = (samples-anchor) @ normal
        offset = float(np.percentile(distances, 90))
        if not 0 <= offset <= 4:
            return None
        lines.append((anchor+normal*offset, direction))
    vertices = []
    for i in range(3):
        first, u = lines[i-1]
        last, v = lines[i]
        matrix = np.column_stack((u, -v))
        if abs(np.linalg.det(matrix)) < .1:
            return None
        point = first+np.linalg.solve(matrix, last-first)[0]*u
        if np.linalg.norm(point-polygon[i]) > 8:
            return None
        vertices.append(point)
    vertices = np.asarray(vertices)
    choices = []
    for i in range(3):
        base = [vertices[i], vertices[(i+1) % 3]]
        tip = vertices[(i+2) % 3]
        for axis in (0, 1):
            cross = 1-axis
            if (abs(base[0][axis]-base[1][axis]) <= 3 and
                    abs(base[0][cross]-base[1][cross]) >= 16 and
                    abs(tip[axis]-np.mean(base, axis=0)[axis]) >= 16 and
                    abs(tip[cross]-np.mean(base, axis=0)[cross]) <= 3):
                choices.append((axis, np.mean(base, axis=0), tip))
    if len(choices) != 1:
        return None
    axis, base, tip = choices[0]
    cross = 1-axis
    forward = 1 if tip[axis] > base[axis] else -1
    if len(border_components) != 1:
        return None
    border = labels == next(iter(border_components))
    contour = vertices.astype(np.float32).reshape(-1, 1, 2)
    by, bx = np.nonzero(border)
    for px, py in zip(bx, by):
        if (cv2.pointPolygonTest(contour, (float(px), float(py)), True) < -3 and
                abs(py-base[cross] if cross == 1 else px-base[cross]) > 3.5):
            return None
    gy, gx = np.nonzero(green[y1:y2, x1:x2])
    for px, py in zip(gx, gy):
        if (border[max(0, py+y1-1):py+y1+2, max(0, px+x1-1):px+x1+2].any() and
                abs(py+y1-base[cross] if cross == 1 else px+x1-base[cross]) > 3.5):
            return None
    if outline_only:
        return {'outline_bbox': [*vertices.min(axis=0).tolist(), *vertices.max(axis=0).tolist()]}
    reach = min(256, max(32, math.ceil(2*np.ptp(vertices, axis=0).max())))
    contacts = []
    for face, direction in ((base, -forward), (tip, forward)):
        rays = []
        for across in range(round(face[cross])-3, round(face[cross])+4):
            start = round(face[axis])-2*direction
            points = []
            for along in (start+direction*k for k in range(reach+3)):
                x, y = (along, across) if axis == 0 else (across, along)
                if not 4 <= x < rgb.shape[1]-4 or not 4 <= y < rgb.shape[0]-4:
                    break
                points.append([x, y])
            if len(points) < 8:
                continue
            hits = [bool(red[y, x]) for x, y in points]
            first = next((i for i, hit in enumerate(hits[:6]) if hit), None)
            if first is None:
                continue
            stop = next((i for i in range(first, len(hits)) if not hits[i]), None)
            if stop is None or stop-first < 8:
                continue
            endpoint = points[stop-1]
            exits = [points[j] for j in range(stop, min(stop+3, len(points)))
                     if green[points[j][1], points[j][0]] and short_ink_transition(rgb, endpoint, points[j])]
            if not exits:
                continue
            thick = False
            for point in points[first+5:stop]:
                x, y = point
                strip = red[y-4:y+5, x] if axis == 0 else red[y, x-4:x+5]
                if strip.sum() > 6:
                    thick = True
                    break
            if not thick:
                rays.append(dict(point=endpoint, green_contact=exits[0], face=face.tolist()))
        if not rays or max(r['point'][cross] for r in rays)-min(r['point'][cross] for r in rays) > 5:
            return None
        middle = np.median([r['point'][cross] for r in rays])
        contacts.append(min(rays, key=lambda r: abs(r['point'][cross]-middle)))
    left, top = max(0, int(bx.min())-1), max(0, int(by.min())-1)
    right, bottom = min(rgb.shape[1], int(bx.max())+2), min(rgb.shape[0], int(by.max())+2)
    gy, gx = np.nonzero(green[top:bottom, left:right])
    for px, py in zip(gx+left, gy+top):
        if (border[max(0, py-1):py+2, max(0, px-1):px+2].any() and
                min(math.dist((px, py), c['point']) for c in contacts) > 4):
            return None
    bounds = [float(vertices[:, 0].min()), float(vertices[:, 1].min()),
              float(vertices[:, 0].max()), float(vertices[:, 1].max())]
    if not 0 <= bounds[0] < bounds[2] <= rgb.shape[1] or not 0 <= bounds[1] < bounds[3] <= rgb.shape[0]:
        return None
    return dict(kind='measured_two_terminal_triangle', outline_bbox=bounds,
                measured_border_vertices=vertices.tolist(), contacts=contacts,
                border_method='Robust raw-red line fits with measured 90th-percentile outward ink extent',
                type_resolved=False, topology_authority=False)
