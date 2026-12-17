"""Image-only port glyph and text-window geometry, independent of OCR or source files."""
import cv2
import numpy as np


def amber_mask(rgb):
    p = rgb.astype(np.int16)
    return (p[:, :, 0] > p[:, :, 2]+25) & (p[:, :, 1] > p[:, :, 2]+25) & (p.min(axis=2) < 180)


def glyph_candidates(rgb):
    p = rgb.astype(np.int16)
    green = (p[:, :, 1] > p[:, :, 0]+25) & (p[:, :, 1] > p[:, :, 2]+25)
    contours, hierarchy = cv2.findContours(amber_mask(rgb).astype(np.uint8), cv2.RETR_TREE,
                                         cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    if hierarchy is None:
        return rows
    for i, contour in enumerate(contours):
        a, b, w, h = cv2.boundingRect(contour)
        if not (5 <= w <= 24 and 5 <= h <= 24 and .55 <= w/h <= 1.8 and hierarchy[0][i][2] >= 0):
            continue
        poly = cv2.approxPolyDP(contour, .035*cv2.arcLength(contour, True), True)
        if not 5 <= len(poly) <= 7:
            continue
        c, d = a+w, b+h
        contacts = []
        for side, point, delta in (('left', [a, (b+d-1)/2], [-1, 0]),
                                   ('right', [c-1, (b+d-1)/2], [1, 0]),
                                   ('top', [(a+c-1)/2, b], [0, -1]),
                                   ('bottom', [(a+c-1)/2, d-1], [0, 1])):
            supported = True
            for step in range(2, 9):
                x, y = [round(point[k]+delta[k]*step) for k in (0, 1)]
                if (not 1 <= x < green.shape[1]-1 or not 1 <= y < green.shape[0]-1
                        or not green[y-1:y+2, x-1:x+2].any()):
                    supported = False
                    break
            if supported:
                contacts.append(dict(side=side, point=point))
        if len(contacts) == 1:
            rows.append(dict(bbox=[a, b, c, d], contact=contacts[0]))
    return rows


def label_window(rgb, row):
    a, b, c, d = row['bbox']
    side = row['contact']['side']
    cx, cy = round((a+c-1)/2), round((b+d-1)/2)
    bounds = {'left': [c+1, cy-24, c+161, cy+12],
              'right': [a-161, cy-24, a-1, cy+12],
              'top': [cx-24, d+1, cx+12, d+161],
              'bottom': [cx-24, b-161, cx+12, b-1]}[side]
    x1, y1, x2, y2 = bounds
    bounds = [max(0, x1), max(0, y1), min(rgb.shape[1], x2), min(rgb.shape[0], y2)]
    x1, y1, x2, y2 = bounds
    return rgb[y1:y2, x1:x2].copy(), bounds
