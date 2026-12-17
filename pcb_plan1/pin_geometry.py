"""Recover single-pin headers from their outlined body and visible lead."""

import re

import cv2
import numpy as np

from .power import _red_mask


HEADER_LABEL = re.compile(r"H[0-9]+[A-Za-z]?")
TESTPOINT_LABEL = re.compile(r"TP[0-9]+[A-Za-z]?")


def recover_header_pins(rgb, texts, detections):
    red = _red_mask(rgb).astype(np.uint8)
    contours, _ = cv2.findContours(red, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (30 <= width <= 55 and 14 <= height <= 30):
            continue
        if cv2.contourArea(contour) < 0.7 * width * height:
            continue
        boxes.append((x, y, x + width, y + height))

    known = {item["designator"] for item in detections}
    used = set()
    for text in texts:
        label = text["text"].strip().upper()
        if not HEADER_LABEL.fullmatch(label) or label in known:
            continue
        tx = (text["bbox"][0] + text["bbox"][2]) / 2
        bottom = text["bbox"][3]
        matches = []
        for box in boxes:
            x1, y1, x2, y2 = box
            if box in used or not (x1 - 8 <= tx <= x2 + 8 and y1 - 30 <= bottom <= y1 + 7):
                continue
            cy = (y1 + y2) // 2
            left_edge = max(0, x1 - 35)
            left = red[max(0, cy - 1):cy + 2, left_edge:x1].any(axis=0)
            right = red[max(0, cy - 1):cy + 2, x2:min(red.shape[1], x2 + 35)].any(axis=0)
            leads = []
            if len(left) and left[-1]:
                start = len(left) - 1
                while start > 0 and left[start - 1]:
                    start -= 1
                if len(left) - start >= 12:
                    leads.append((left_edge + start, cy))
            if len(right) and right[0]:
                end = 0
                while end + 1 < len(right) and right[end + 1]:
                    end += 1
                if end + 1 >= 12:
                    leads.append((x2 + end, cy))
            if len(leads) != 1:
                continue
            matches.append((abs(tx - (x1 + x2) / 2) + abs(bottom - y1), box, leads[0]))
        if not matches:
            continue
        _, box, point = min(matches)
        used.add(box)
        x1, y1, x2, y2 = box
        detections.append({
            "designator": label, "type": "pin", "bbox": [float(v) for v in box],
            "centre": [(x1 + x2) / 2, (y1 + y2) / 2],
            "orientation": "box", "text_anchor": text,
            "name": label, "value": None,
            "pins": [{"number": 1, "name": "1", "point": [float(point[0]), float(point[1])]}],
            "score": float(text.get("score", 0.0)),
        })
        known.add(label)


def observe_testpoint_symbols(rgb):
    """Return measured ring/stem/contact candidates without assigning labels."""
    red = _red_mask(rgb).astype(np.uint8)
    pixels = np.asarray(rgb).astype(np.int16)
    green = ((pixels[:, :, 1] > pixels[:, :, 0] + 20)
             & (pixels[:, :, 1] > pixels[:, :, 2] + 10)
             & (pixels[:, :, 1] > 70))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
    symbols = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        vertical_shape = 10 <= width <= 32 and 1.7 <= height / width <= 2.8
        horizontal_shape = 9 <= height <= 23 and 1.7 <= width / height <= 3.5
        if not (vertical_shape or horizontal_shape):
            continue
        patch = (labels[y:y + height, x:x + width] == index)
        if vertical_shape:
            ring_rows = min(width, height // 2)
            upper = int(patch[:ring_rows].sum())
            stem = patch[ring_rows:].sum(axis=1)
            if upper < 2.4 * width or not len(stem) or int(stem.max()) > 4:
                continue
            if upper < 1.5 * int(stem.sum()):
                continue
            cx = x + width // 2
            contact_top = y + height - 2
            contact_left = max(0, cx - 8)
            contact = green[contact_top:min(green.shape[0], y + height + 18),
                            contact_left:min(green.shape[1], cx + 9)]
            if not contact.size:
                continue
            horizontal = int(contact.sum(axis=1).max()) >= 7
            centre_column = contact[:, cx - contact_left]
            vertical = int(centre_column.sum()) >= 7
            if not (horizontal or vertical):
                continue
            horizontal_y = contact_top + int(contact.sum(axis=1).argmax())
            vertical_y = contact_top + int(np.flatnonzero(centre_column)[0]) if vertical else None
            contact_y = (horizontal_y if horizontal and
                         (vertical_y is None or horizontal_y - vertical_y <= 6)
                         else vertical_y)
            symbols.append((x, y, width, height, cx, contact_y, "v"))
        else:
            middle = width // 2
            left = int(patch[:, :middle].sum())
            right = int(patch[:, middle:].sum())
            ring, stem = max(left, right), min(left, right)
            if ring < 3 * height or ring < 2 * stem:
                continue
            stem_on_left = right > left
            contact_left = max(0, x - 18) if stem_on_left else x + width - 2
            contact_right = x + 2 if stem_on_left else min(green.shape[1], x + width + 18)
            contact_top = max(0, y + height // 2 - 6)
            contact = green[contact_top:min(green.shape[0], y + height // 2 + 7),
                            contact_left:contact_right]
            if not contact.size or int(contact.sum(axis=1).max()) < 7:
                continue
            row = int(contact.sum(axis=1).argmax())
            columns = np.flatnonzero(contact[row])
            contact_x = (contact_left + int(columns[-1] if stem_on_left else columns[0]))
            symbols.append((x, y, width, height, contact_x, contact_top + row, "h"))

    return symbols


def recover_testpoints(rgb, texts, detections):
    """Legacy labelled recovery; geometry is shared with global ownership."""
    symbols = observe_testpoint_symbols(rgb)
    known = {item["designator"] for item in detections}
    used = set()
    for text in texts:
        raw = text["text"].strip().upper()
        prefix = re.match(r"^(TP[0-9]+[A-Za-z]?)(?=\s)", raw)
        label = prefix.group(1) if prefix else raw
        if (not TESTPOINT_LABEL.fullmatch(label) or label in known or
                float(text.get("score", 0.0)) < 0.8):
            continue
        tx1, ty1, tx2, ty2 = text["bbox"]
        if prefix:
            tx2 = tx1 + (tx2 - tx1) * len(label) / len(raw)
        matches = []
        for symbol in symbols:
            x, y, width, height, _, _, _ = symbol
            gap_x = max(x - tx2, tx1 - (x + width), 0)
            gap_y = max(y - ty2, ty1 - (y + height), 0)
            if symbol in used or gap_x > 18 or gap_y > 14:
                continue
            distance = (abs((tx1 + tx2) / 2 - (x + width / 2)) +
                        abs((ty1 + ty2) / 2 - (y + height / 2)))
            matches.append((gap_x + gap_y + 0.1 * distance, symbol))
        if not matches:
            continue
        _, symbol = min(matches)
        used.add(symbol)
        x, y, width, height, contact_x, contact_y, orientation = symbol
        if orientation == "v":
            margin = 0.12 * width
            box = [x - margin, y - margin, x + width + margin,
                   y + height + 0.25 * height]
        else:
            box = [x - 0.08 * width, y - 0.12 * height,
                   x + width + 0.08 * width, y + height + 0.12 * height]
        detections.append({
            "designator": label, "type": "testpoint", "bbox": [float(v) for v in box],
            "wire_bbox": None,
            "centre": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
            "orientation": orientation, "text_anchor": text,
            "name": label, "value": None,
            "pins": [{"number": 1, "name": "1", "point": [float(contact_x), float(contact_y)]}],
            "score": float(text["score"]),
        })
        known.add(label)


def testpoint_detection(symbol, text):
    """Construct one legacy-shaped detection from an observed symbol and word."""
    x,y,width,height,contact_x,contact_y,orientation=symbol
    if orientation=='v':
        margin=.12*width
        box=[x-margin,y-margin,x+width+margin,y+height+.25*height]
    else:
        box=[x-.08*width,y-.12*height,x+width+.08*width,y+height+.12*height]
    label=text['text']
    return dict(designator=label,type='testpoint',bbox=[float(v) for v in box],wire_bbox=None,
        centre=[(box[0]+box[2])/2,(box[1]+box[3])/2],orientation=orientation,text_anchor=text,
        name=label,value=None,pins=[dict(number=1,name='1',point=[float(contact_x),float(contact_y)])],
        score=float(text['score']))
