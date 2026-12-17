"""Conservative IC pin candidates from visible labels beside a detected box."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


NUMBER = re.compile(r"\d{1,3}")
LIBRARY_NUMBER = re.compile(r"(?:\d{1,3}|[A-Z]{1,2}\d{1,3})", re.I)
EDGE_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9+/-]*")


def load_pin_library(path):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    for part, record in data.items():
        by_number = {}
        for pin in record.get("pins", []):
            number = str(pin.get("number", "")).strip()
            name = str(pin.get("name", "")).strip()
            if number and name:
                by_number.setdefault(number, Counter())[name] += 1
        result[part.upper()] = {
            number: names.most_common(1)[0][0] for number, names in by_number.items()
            if len(names) == 1 or names.most_common(2)[0][1] > names.most_common(2)[1][1]
        }
    return result


def detect_ic_pins(detections, texts, library, edge_gap=36, outward=25, red=None):
    """Attach library-backed pins with visible numbers or unique names at a box edge.

    The part library supplies names and numbers, never pin positions.
    """
    for item in detections:
        if item.get("type") != "box":
            continue
        part = str(item.get("name") or "").upper()
        names = library.get(part, {})
        if not names:
            item["pins"] = detect_numbered_edge_pins(item, texts)
            item['pin_candidate_origin'] = 'coarse_numbered_edge'
            continue
        item['pin_candidate_origin'] = 'library_edge_candidates'
        reverse = {}
        for number, name in names.items():
            reverse.setdefault(name.upper(), set()).add(number)
        x1, y1, x2, y2 = item["bbox"]
        found = {}
        repeated = {}
        for text in texts:
            label = str(text.get("text", "")).strip()
            if LIBRARY_NUMBER.fullmatch(label) and label.upper() in names:
                number = label.upper()
            elif len(reverse.get(label.upper(), ())) == 1:
                number = next(iter(reverse[label.upper()]))
            elif len(reverse.get(label.upper(), ())) > 1:
                number = None
            else:
                continue
            a, b, c, d = text["bbox"]
            tx, ty = (a + c) / 2, (b + d) / 2
            if not y1 - 6 <= ty <= y2 + 6:
                continue
            left_gap, right_gap = abs(tx - x1), abs(tx - x2)
            label_gap = max(edge_gap, min(50.0, (c - a) / 2.0 + 10.0))
            if min(left_gap, right_gap) > label_gap:
                continue
            side = -1 if left_gap < right_gap else 1
            point = [x1 - outward if side < 0 else x2 + outward, ty]
            if number is None:
                repeated.setdefault((label.upper(), side), []).append((ty, point))
                continue
            candidate = {"number": number, "name": names[number], "point": point}
            confidence = min(left_gap, right_gap)
            if number not in found or confidence < found[number][0]:
                found[number] = confidence, candidate
        for (label, side), observed in repeated.items():
            numbers = reverse[label]
            if (len(observed) != len(numbers) or
                    any(number in found for number in numbers) or
                    not all(number.isdigit() for number in numbers)):
                continue
            ordered_numbers = sorted(numbers, key=int, reverse=side > 0)
            for number, (_, point) in zip(ordered_numbers, sorted(observed)):
                found[number] = (0.0, {"number": number, "name": names[number],
                                       "point": point})
        item["pins"] = [found[number][1] for number in sorted(
            found, key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else n))]
        vertical_pins = detect_three_pin_vertical_leads(item, texts, names, red)
        if not vertical_pins:
            vertical_pins = detect_three_pin_bottom_leads(item, texts, names, red)
        if vertical_pins:
            item["pins"] = vertical_pins
        else:
            missing_pin = detect_single_missing_side_pin(item, names, red)
            if missing_pin:
                item["pins"].append(missing_pin)


def detect_single_missing_side_pin(item, names, red, reach=55):
    """Fill one library-known pin only when one unoccupied red lead is visible."""
    if red is None or len(names) < 3:
        return None
    found = {pin["number"] for pin in item["pins"]}
    missing = names.keys() - found
    if len(missing) != 1 or len(found) != len(names) - 1:
        return None
    x1, y1, x2, y2 = item["bbox"]
    height, width = red.shape
    top, bottom = max(0, round(y1) + 5), min(height, round(y2) - 4)
    if bottom <= top:
        return None
    candidates = []
    for side, left, right in (("left", max(0, round(x1) - reach), round(x1) - 2),
                              ("right", round(x2) + 2, min(width, round(x2) + reach))):
        if right - left < 12:
            continue
        strength = np.count_nonzero(red[top:bottom, left:right], axis=1)
        active = np.flatnonzero(strength >= 12)
        groups = []
        for index in active:
            y = top + int(index)
            if groups and y - groups[-1][-1] <= 2:
                groups[-1].append(y)
            else:
                groups.append([y])
        for group in groups:
            y = (group[0] + group[-1]) / 2
            row = round(y)
            xs = np.flatnonzero(red[row, left:right])
            if len(xs) < 12:
                continue
            tip = left + (int(xs[0]) if side == "left" else int(xs[-1]))
            if any(abs(pin["point"][1] - y) <= 12 and
                   ((side == "left" and pin["point"][0] < x1) or
                    (side == "right" and pin["point"][0] > x2))
                   for pin in item["pins"]):
                continue
            same_side = [pin["point"][0] for pin in item["pins"]
                         if (side == "left" and pin["point"][0] < x1) or
                         (side == "right" and pin["point"][0] > x2)]
            if len(same_side) >= 2 and abs(tip - float(np.median(same_side))) > 15:
                tip = float(np.median(same_side))
            candidates.append([float(tip), y])
    if len(candidates) != 1:
        return None
    number = next(iter(missing))
    return {"number": number, "name": names[number], "point": candidates[0]}


def detect_three_pin_vertical_leads(item, texts, names, red):
    """Map three visible top/bottom leads to independently read pin labels."""
    if red is None or set(names) != {"1", "2", "3"}:
        return []
    x1, y1, x2, y2 = item["bbox"]
    if not (70 <= x2 - x1 <= 150 and 55 <= y2 - y1 <= 180):
        return []
    height, width = red.shape
    left, right = max(0, round(x1) + 8), min(width, round(x2) - 7)
    if right <= left:
        return []
    candidates = []
    for side, start, stop in (("top", max(0, round(y1) - 48), round(y1) - 2),
                              ("bottom", round(y2) + 2, min(height, round(y2) + 48))):
        if stop - start < 12:
            continue
        strength = np.count_nonzero(red[start:stop, left:right], axis=0)
        active = np.flatnonzero(strength >= 12)
        groups = []
        for index in active:
            x = left + int(index)
            if groups and x - groups[-1][-1] <= 2:
                groups[-1].append(x)
            else:
                groups.append([x])
        for group in groups:
            x = (group[0] + group[-1]) / 2
            column = round(x)
            ys = np.flatnonzero(red[start:stop, column])
            if len(ys) < 12:
                continue
            tip = start + (int(ys[0]) if side == "top" else int(ys[-1]))
            candidates.append((x, float(tip)))
    if len(candidates) != 3 or len({y < y1 for _, y in candidates}) != 2:
        return []
    reverse = {name.upper(): number for number, name in names.items()}
    matched = {}
    for text in texts:
        label = str(text.get("text", "")).strip()
        number = label if label in names else reverse.get(label.upper())
        if number is None:
            continue
        a, b, c, d = text["bbox"]
        tx, ty = (a + c) / 2, (b + d) / 2
        if not (x1 - 15 <= tx <= x2 + 15 and y1 - 25 <= ty <= y2 + 25):
            continue
        nearest = min(range(3), key=lambda index: abs(tx - candidates[index][0]))
        gap = abs(tx - candidates[nearest][0])
        if gap > 16:
            continue
        if number not in matched or gap < matched[number][0]:
            matched[number] = (gap, nearest)
    if set(matched) != {"1", "2", "3"} or len({index for _, index in matched.values()}) != 3:
        return []
    return [{"number": number, "name": names[number],
             "point": list(candidates[matched[number][1]])}
            for number in ("1", "2", "3")]


def detect_three_pin_bottom_leads(item, texts, names, red, outward=20):
    """Use visible red stubs for a library-backed three-pin bottom-edge IC."""
    if red is None or set(names) != {"1", "2", "3"}:
        return []
    x1, y1, x2, y2 = item["bbox"]
    if not (55 <= x2 - x1 <= 130 and 65 <= y2 - y1 <= 180):
        return []
    visible_names = {str(text.get("text", "")).strip().upper()
                     for text in texts
                     if x1 <= (text["bbox"][0] + text["bbox"][2]) / 2 <= x2 and
                     y1 <= (text["bbox"][1] + text["bbox"][3]) / 2 <= y2 and
                     text["bbox"][3] - text["bbox"][1] >
                     text["bbox"][2] - text["bbox"][0]}
    if not visible_names.intersection(name.upper() for name in names.values()):
        return []
    height, width = red.shape
    left, right = max(0, round(x1) + 8), min(width, round(x2) - 7)
    top, bottom = max(0, round(y2) + 2), min(height, round(y2) + outward)
    if right <= left or bottom - top < 12:
        return []
    strength = np.count_nonzero(red[top:bottom, left:right], axis=0)
    active = np.flatnonzero(strength >= 10)
    groups = []
    for index in active:
        x = left + int(index)
        if groups and x - groups[-1][-1] <= 2:
            groups[-1].append(x)
        else:
            groups.append([x])
    if len(groups) != 3:
        return []
    centres = [(group[0] + group[-1]) / 2 for group in groups]
    gaps = [centres[i + 1] - centres[i] for i in range(2)]
    if min(gaps) < 12 or max(gaps) > 35 or abs(gaps[0] - gaps[1]) > 6:
        return []
    return [{"number": str(number), "name": names[str(number)],
             "point": [centres[number - 1], y2 + outward]}
            for number in (1, 2, 3)]


def detect_numbered_edge_pins(item, texts, outward=20):
    """Read an unlisted connector only when visible labels have numbering anchors."""
    header_pins = detect_small_header_pins(item, texts)
    if header_pins:
        return header_pins
    x1, y1, x2, y2 = item["bbox"]
    width = x2 - x1
    if width < 60 or y2 - y1 < 120:
        return []
    right_labels = []
    right_numbers = []
    left_labels = []
    left_numbers = []
    for text in texts:
        label = str(text.get("text", "")).strip()
        a, b, c, d = text["bbox"]
        tx, ty = (a + c) / 2, (b + d) / 2
        if not y1 - 8 <= ty <= y2 + 8:
            continue
        if EDGE_LABEL.fullmatch(label) and x1 + width * 0.48 <= tx <= x2 + 3:
            right_labels.append((ty, label))
        elif NUMBER.fullmatch(label) and x2 - 3 <= tx <= x2 + 38:
            right_numbers.append((ty, int(label)))
        if EDGE_LABEL.fullmatch(label) and x1 <= tx <= x1 + width * 0.48:
            left_labels.append((ty, label))
        elif NUMBER.fullmatch(label) and x1 - 38 <= tx <= x1 + 4:
            left_numbers.append((ty, int(label)))
    right_labels.sort()
    right_numbers.sort()
    count = len(right_labels)
    if count < 8:
        return []
    two_right = (len(right_numbers) >= 2 and
                 right_numbers[0][1] == count and
                 right_numbers[1][1] == count - 1 and
                 abs(right_numbers[0][0] - right_labels[0][0]) <= 18 and
                 abs(right_numbers[1][0] - right_labels[1][0]) <= 18)
    right_and_left = (len(right_numbers) >= 1 and
                      right_numbers[0][1] == count - 1 and
                      abs(right_numbers[0][0] - right_labels[1][0]) <= 18 and
                      {count + 1, count + 2}.issubset(
                          {number for _, number in left_numbers}) and
                      len(left_labels) >= 2)
    if not (two_right or right_and_left):
        return []
    gaps = [right_labels[i + 1][0] - right_labels[i][0] for i in range(count - 1)]
    if min(gaps) < 8 or max(gaps) > 35:
        return []
    pins = [
        {"number": str(count - index), "name": label,
         "point": [x2 + outward, ty]}
        for index, (ty, label) in enumerate(right_labels)
    ]
    for ty, label in left_labels:
        nearby = [(abs(ty - ny), number) for ny, number in left_numbers
                  if number > count and abs(ty - ny) <= 18]
        if nearby:
            number = min(nearby)[1]
            pins.append({"number": str(number), "name": label,
                         "point": [x1 - outward, ty]})
    return pins


def detect_small_header_pins(item, texts, outward=28):
    """Read short, regularly spaced connector numbers, including stacked OCR digits."""
    if not re.fullmatch(r"H\d+[A-Za-z]?", str(item.get("designator") or ""), re.I):
        return []
    x1, y1, x2, y2 = item["bbox"]
    if not (45 <= x2 - x1 <= 90 and 80 <= y2 - y1 <= 180):
        return []
    numbers = []
    for text in texts:
        label = str(text.get("text", "")).strip()
        a, b, c, d = text["bbox"]
        tx = (a + c) / 2
        if not (x1 - 2 <= tx <= x1 + (x2 - x1) * 0.55 and
                y1 + 5 <= b and d <= y2 - 5):
            continue
        if re.fullmatch(r"[1-9]", label):
            numbers.append((int(label), (b + d) / 2))
        elif (re.fullmatch(r"[1-9][0-9]", label) and
              d - b >= 1.7 * (c - a)):
            step = (d - b) / 2
            numbers.extend((int(digit), b + step * (index + 0.5))
                           for index, digit in enumerate(label))
    numbers.sort(key=lambda pair: pair[1])
    if len(numbers) < 2 or len(numbers) > 8:
        return []
    if [number for number, _ in numbers] != list(range(1, len(numbers) + 1)):
        return []
    gaps = [numbers[i + 1][1] - numbers[i][1] for i in range(len(numbers) - 1)]
    if min(gaps) < 16 or max(gaps) > 40:
        return []
    return [{"number": str(number), "name": str(number),
             "point": [x1 - outward, y]}
            for number, y in numbers]
