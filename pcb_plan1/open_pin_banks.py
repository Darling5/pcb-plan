"""Image-only open pin-bank proposals; geometry does not invent pin identity."""
import re

import numpy as np

from .power import _red_mask
from .wire import _runs


def find_open_pin_banks(rgb):
    """Find horizontal repeated leads with a short open glyph and wire contact.

    This is a proposal stage, not a connector classifier or network update.
    Other orientations and disconnected/NC rows are intentionally unresolved.
    """
    red = _red_mask(rgb)
    p = rgb.astype("int16")
    green = (p[:, :, 1] > p[:, :, 0] + 25) & (p[:, :, 1] > p[:, :, 2] + 25)
    rows = []
    # An odd opening kernel has a symmetric anchor under image reflection.
    for run in _runs(red.astype("uint8"), True, 13, 5):
        a, b, y = run["a"], run["b"], run["fixed"]
        if not (8 <= a < b < red.shape[1] - 8 and 8 <= y < red.shape[0] - 8):
            continue
        contacts = [bool(green[y - 1:y + 2, x - 1:x + 2].any()) for x in (a, b)]
        if sum(contacts) != 1:
            continue
        tip, glyph = (a, b) if contacts[0] else (b, a)
        ys, xs = np.where(green[y - 1:y + 2, tip - 1:tip + 2])
        contact = min(((int(x + tip - 1), int(yy + y - 1)) for yy, x in zip(ys, xs)),
                      key=lambda q: ((q[0] - tip) ** 2 + (q[1] - y) ** 2, q))
        patch = red[y - 5:y + 6, glyph - 4:glyph + 5]
        if not patch[:4].any() or not patch[7:].any():
            continue
        # An IC body wall continues vertically; an open chevron ends locally.
        wall = red[y - 8:y + 9, glyph - 1:glyph + 2].any(axis=1)
        if wall[:7].all() or wall[-7:].all():
            continue
        rows.append({"start": [float(glyph), float(y)], "point": [float(v) for v in contact],
                     "a": a, "b": b, "direction": 1 if tip == b else -1})
    groups = []
    for row in sorted(rows, key=lambda r: (r["direction"], r["a"], r["b"], r["point"][1])):
        matches = [g for g in groups if all(r["direction"] == row["direction"] and
                   abs(r["a"] - row["a"]) <= 3 and abs(r["b"] - row["b"]) <= 3 for r in g)]
        if len(matches) == 1:
            matches[0].append(row)
        else:
            groups.append([row])
    banks = []
    for group in groups:
        ordered = sorted(group, key=lambda r: r["point"][1])
        if len(ordered) < 3:
            continue
        gaps = np.diff([r["point"][1] for r in ordered])
        pitch = float(np.median(gaps))
        if not 5 <= pitch <= 40:
            continue
        chunks = [[]]
        for row in ordered:
            if chunks[-1] and row["point"][1] - chunks[-1][-1]["point"][1] > 1.8 * pitch:
                chunks.append([])
            chunks[-1].append(row)
        for chunk in chunks:
            if len(chunk) < 3:
                continue
            local_gaps = np.diff([r["point"][1] for r in chunk])
            if not np.all(np.abs(local_gaps - pitch) <= .25 * pitch):
                continue
            banks.append({"rows": chunk, "pitch": pitch,
                          "bounds": [min(r["a"] for r in chunk), chunk[0]["point"][1],
                                     max(r["b"] for r in chunk), chunk[-1]["point"][1]]})
    return banks


def associate_visible_text(banks, texts):
    """Associate only observed header tokens and numbers, never sequence-fill."""
    result = []
    for bank in banks:
        a, top, b, _ = bank["bounds"]
        pitch = bank["pitch"]
        headers = [t for t in texts if t.get("score", 0) >= .85 and
                   re.fullmatch(r"[A-Z][A-Z0-9_]*[0-9][A-Z]?", t["text"].strip(), re.I) and
                   a - 15 <= (t["bbox"][0] + t["bbox"][2]) / 2 <= b + 15 and
                   0 < top - t["bbox"][3] <= 3 * pitch]
        observations = []
        for row in bank["rows"]:
            matches = []
            for text in texts:
                match = re.match(r"^([0-9]{1,3})(?:\s+|$)", text["text"].strip())
                if (match and text.get("score", 0) >= .85 and
                        a - 3 <= text["bbox"][0] <= b + 3 and
                        abs(text["bbox"][3] - row["point"][1]) <= .35 * pitch):
                    matches.append({"number": match.group(1), "text": text})
            observations.append({"point": row["point"],
                                 "number": matches[0]["number"] if len(matches) == 1 else None,
                                 "evidence": matches})
        # Repeated observed numbers are ambiguity, not a license to renumber.
        repeated = {r["number"] for r in observations if r["number"] is not None and
                    sum(other["number"] == r["number"] for other in observations) > 1}
        for row in observations:
            if row["number"] in repeated:
                row["number"] = None
        result.append({**bank, "reference": headers[0]["text"].strip() if len(headers) == 1 else None,
                       "header_evidence": headers, "observations": observations,
                       "proposal_only": True})
    return result
