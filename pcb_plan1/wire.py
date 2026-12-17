"""Wire extraction: adaptive ink -> stroke mask -> GT-shaped segment graph.

Why this module exists
----------------------
The first wire extractor (`vision.wire_mask` + `vision.extract_wires`) assumed the
wires are *green*. Measured over the official ten, that assumption is wrong for
case 1 outright (0.0% green -- the sheet is pure greyscale) and the mono fallback
deletes whole component boxes, cutting the wire where it passes under a symbol.

The second problem is subtler and was only found by measuring: **the mask was
already right; the vectorisation was wrong.**  `segment.split_wires` recovers
96.8% of the ground-truth wire pixels (59 074 / 61 045), yet only 6.2% of the
ground-truth *segments* matched. The cause is a decomposition mismatch:

    ground truth draws each net as a polyline graph -- 831 edges over 969 nodes,
    split at **every** junction and corner (514 leaves, 246 corners, 206 T/X);
    ``_orientation_segments`` returns *maximal collinear runs*, which run straight
    through a T junction instead of stopping at it.

One merged run can never match the two or three ground-truth edges it spans,
because the official segment metric is a **max endpoint distance** test
(`seg_match_cost`, ``line_tol`` 5 px). So the fix is not a better mask -- it is
cutting the runs at the junctions.

What this module does
---------------------
1. ``stroke_mask`` -- background-relative ink, minus OCR text boxes, minus
   symbol bodies, then keep only strokes that are long *and* thin.
2. ``cut_runs`` -- split runs at real/undecided junctions and on-stroke pins.
   A crossing explicitly classified as disconnected leaves both runs whole.
3. ``diagonal_segments`` -- 6.3% of the ground-truth edges are not axis aligned
   (29 at ~45 degrees), and the run machinery cannot see them at all.

Limitations
-----------
* The stroke thickness model is a single global ``max_thickness``. Measured on
  the official sheets the wire is 3-4 px, the capacitor plate 5 px, the resistor
  body 8 px, so the separation is narrow but real. A sheet drawn at another scale
  must be re-measured (same caveat as ``segment``).
* ``min_length`` is the discriminator between a wire and a capacitor plate
  (48 px). It is scale dependent for the same reason.
* Bus and wire are the same stroke here; the module does not try to tell them
  apart.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .io_utils import require

# 官方十例实测：导线笔画 3-4px，电容极板 5px，电阻体 8px，引脚残端 4px。
DEFAULT_MIN_LENGTH = 40
DEFAULT_MAX_THICKNESS = 5
DEFAULT_TEXT_PAD = -4
DEFAULT_INK_THRESHOLD = 60.0
#: 引脚引线（symbol lead）的游程下限。``min_wire_length`` 把「不是一条 net 边」的短游程
#: 全丢了 —— 对**输出**是对的，但无源引脚唯一连接轨道的墨迹就是这条短引线。官方十例实测
#: 引线长 22-42px，字形笔画 5-15px，所以 10 只是「别把 1px 噪声当引线」的兜底，
#: 真正的判据是下面 ``pin_lead_segments`` 的「引脚落在游程上」。
DEFAULT_PIN_LEAD_MIN = 10
DEFAULT_PIN_LEAD_TOL = 2.5


def _runs(mask, horizontal, min_length, max_thickness):
    """Maximal collinear runs, keeping only those thin enough to be a wire.

    Returns a list of ``{"a": int, "b": int, "fixed": int, "thickness": int}``
    where ``a``/``b`` are inclusive pixel indices along the run axis and
    ``fixed`` is the perpendicular coordinate (the median row for a horizontal
    run, the median column for a vertical one).

    ``vision._orientation_segments`` groups rows by *identical extent*, so one
    4 px stroke whose bottom row happens to be 2 px shorter comes back as **two**
    runs -- measured on official case 1, the wire at row 55/57 and the one at
    114/116 are each one stroke. Left alone that doubles the run count and then
    the segment count (404 segments for 125 ground-truth edges). The fix is
    ``merge_collinear_runs`` below, not a smaller ``min_length``.
    """
    from .vision import _orientation_segments

    segments, widths = _orientation_segments(mask, horizontal, min_length)
    out = []
    for segment, thickness in zip(segments, widths):
        if thickness > max_thickness:
            continue
        (x1, y1), (x2, y2) = segment
        if horizontal:
            out.append({"a": int(x1), "b": int(x2), "fixed": int(round(y1)),
                        "thickness": int(thickness)})
        else:
            out.append({"a": int(y1), "b": int(y2), "fixed": int(round(x1)),
                        "thickness": int(thickness)})
    return merge_collinear_runs(out, max_gap=max(1, max_thickness - 1))


def merge_collinear_runs(runs, max_gap=2):
    """Merge parallel runs that are really the two edges of one stroke.

    Two runs merge when their perpendicular coordinates are within ``max_gap``
    **and** their along-axis spans overlap. The merged ``fixed`` is the length
    weighted mean, which is the stroke's centreline rather than either edge --
    this matters because the official segment metric compares endpoints, so an
    edge-of-stroke centreline is already 1-2 px of the 5 px budget.

    Union-find rather than a single pass: merging A and B can make the result
    adjacent to C, and a one-pass sweep leaves those unmerged depending on the
    input order. Deterministic because the output is sorted.
    """
    require(max_gap >= 0, "max_gap 不能为负")
    if len(runs) < 2:
        return list(runs)

    parent = list(range(len(runs)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    order = sorted(range(len(runs)),
                   key=lambda i: (runs[i]["fixed"], runs[i]["a"], runs[i]["b"]))
    for position, i in enumerate(order):
        for j in order[position + 1:]:
            if runs[j]["fixed"] - runs[i]["fixed"] > max_gap:
                break
            if runs[j]["a"] <= runs[i]["b"] and runs[i]["a"] <= runs[j]["b"]:
                union(i, j)

    groups = {}
    for index in range(len(runs)):
        groups.setdefault(find(index), []).append(runs[index])

    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(dict(members[0]))
            continue
        weight = sum(max(1, m["b"] - m["a"] + 1) for m in members)
        centre = sum(m["fixed"] * max(1, m["b"] - m["a"] + 1) for m in members) / weight
        merged.append({
            "a": min(m["a"] for m in members),
            "b": max(m["b"] for m in members),
            "fixed": int(round(centre)),
            "thickness": sum(m["thickness"] for m in members),
        })
    merged.sort(key=lambda r: (r["fixed"], r["a"]))
    return merged


def _project(point, segment):
    """Distance, clamped parameter and nearest point on a segment (zero-length safe)."""
    a, b = segment
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.dist(point, a), 0.0, a
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2
    t = min(1.0, max(0.0, t))
    nearest = (a[0] + t * dx, a[1] + t * dy)
    return math.dist(point, nearest), t, nearest


def pin_lead_segments(mask, pins, min_length, max_thickness, rails=(),
                      floor=DEFAULT_PIN_LEAD_MIN, pin_tol=DEFAULT_PIN_LEAD_TOL,
                      reach_tol=2.0, skip_radius=15.0):
    """Bridge a floating pin to the rail its own lead reaches: connectivity only.

    ``_runs`` drops every run shorter than ``min_wire_length``. That is right for
    the *emitted* edges -- a 30 px lead is not a drawn net edge the ``NetLineF1``
    metric wants. But it is often the only ink joining a passive pin to its rail:
    measured on the official ten, nine pins sit 19-33 px from the nearest emitted
    wire purely because their lead (22-42 px) was filtered at the *run* level, not
    because the ink is missing. ``connectors`` cannot recover them either -- that
    set only holds pieces ``min_segment_length`` cut out of a run that *was*
    extracted, so a run never extracted is invisible to it.

    The connector is emitted **from the pin point to the rail point**, not as the
    whole short run. The run is a maximal collinear stroke and routinely overshoots
    (measured case 1 ``C159.2``: the stroke runs 615..656 while the ground-truth
    lead is only 615..639 -- the tail past the pin is the *other* pin's ink), so
    emitting it whole would bridge two nets.

    The rail is chosen as the nearest one the pin **cannot already reach** within
    ``skip_radius`` (the topology ``snap``), because a pin inside ``snap`` of a wire
    is attached there already and needs no lead. That exclusion is what picks the
    right rail when a *nearer* wire belongs to a different net: measured case 1
    ``C159.2`` sits 14 px above an unrelated wire and 24 px below its own rail, and
    the ground truth draws the lead to the *farther* one. The rail point must also
    lie on the run's axis (within ``reach_tol``) and inside the run's span, so the
    bridge follows real ink.

    Returns ``[[pin, rail_point], ...]`` in image coordinates. The caller adds them
    to ``connectors``: they take part in every physical join but are never written
    out as net edges.
    """
    require(floor >= 3, "pin_lead 游程下限至少为 3")
    points = [(float(p[0]), float(p[1])) for p in pins or ()]
    if not points:
        return []
    rail_list = [(tuple(seg[0]), tuple(seg[1])) for seg in rails]
    out = []
    for horizontal in (True, False):
        for run in _runs(mask, horizontal, floor, max_thickness):
            length = run["b"] - run["a"] + 1
            if length >= min_length:
                continue                      # already an emitted-edge candidate
            for px, py in points:
                perp = abs(py - run["fixed"]) if horizontal else abs(px - run["fixed"])
                if perp > pin_tol:
                    continue
                along = px if horizontal else py
                if not (run["a"] - 3 <= along <= run["b"] + 3):
                    continue
                pin = (px, py)
                best, best_d = None, None
                for rail in rail_list:
                    d, _t, nearest = _project(pin, rail)
                    if d <= skip_radius:
                        continue              # already reachable: no lead needed
                    # the rail point must lie on this run's axis, inside its span
                    off = abs(nearest[1] - run["fixed"]) if horizontal \
                        else abs(nearest[0] - run["fixed"])
                    if off > reach_tol:
                        continue
                    axis = nearest[0] if horizontal else nearest[1]
                    if not (run["a"] - reach_tol <= axis <= run["b"] + reach_tol):
                        continue
                    if best_d is None or d < best_d:
                        best, best_d = nearest, d
                if best is not None:
                    out.append([[px, py], [float(best[0]), float(best[1])]])
    return out


def _run_span(run, horizontal):
    """Run as an inclusive box ``(x1, y1, x2, y2)`` in image coordinates."""
    if horizontal:
        return (run["a"], run["fixed"], run["b"], run["fixed"])
    return (run["fixed"], run["a"], run["fixed"], run["b"])


def cut_runs(horizontal_runs, vertical_runs, pins=(), pin_perp_tol=2.0, pad=1,
             disconnected=()):
    """Split runs where another stroke connects or may connect.

    A cut is placed where a perpendicular run **crosses or terminates on** this
    run, unless the crossing is explicitly disconnected, and where a pin point
    lies **on** it. This turns a merged run into the ground-truth edges.

    ``pin_perp_tol`` is a *cutting* tolerance and must not be confused with
    ``topology.snap`` (an *attachment* tolerance of 15 px). Measured on official
    case 1: using 15 px for both put 53 cuts on 59 runs, and most of those pins
    were merely *near* the stroke -- the cut landed on the stroke's own
    perpendicular foot instead of at a real vertex, and every such cut is a
    ground-truth edge split in two. Two pixels is enough because a pin that
    attaches to a wire is drawn touching it.

    Returns ``[(segment, source), ...]`` with ``segment`` as
    ``[[x1, y1], [x2, y2]]`` in image coordinates. ``source`` records why the
    run was cut, so a caller can attribute a missing edge to a missing junction.
    """
    for run in horizontal_runs:
        require(run["b"] >= run["a"], "游程端点必须有序")
    for run in vertical_runs:
        require(run["b"] >= run["a"], "游程端点必须有序")

    out = []
    disconnected = {(int(round(x)), int(round(y))) for x, y in disconnected}
    for horizontal, this_runs, other_runs in ((True, horizontal_runs, vertical_runs),
                                              (False, vertical_runs, horizontal_runs)):
        for run in this_runs:
            lo, hi, fixed = run["a"], run["b"], run["fixed"]
            cuts = {lo, hi}
            sources = {lo: "endpoint", hi: "endpoint"}

            for other in other_runs:
                # ``other`` is perpendicular: its ``fixed`` is an along-this-axis
                # coordinate, its ``a``/``b`` span the perpendicular axis.
                along = other["fixed"]
                if not (lo - pad <= along <= hi + pad):
                    continue
                if other["a"] - pad <= fixed <= other["b"] + pad:
                    crossing = (along, fixed) if horizontal else (fixed, along)
                    if crossing in disconnected:
                        continue
                    point = max(lo, min(hi, along))
                    if point not in cuts:
                        cuts.add(point)
                        sources[point] = "junction"

            for pin in pins or ():
                x, y = float(pin[0]), float(pin[1])
                along = x if horizontal else y
                across = y if horizontal else x
                if abs(across - fixed) > pin_perp_tol:
                    continue
                if not (lo + pad < along < hi - pad):
                    continue
                point = int(round(along))
                if point not in cuts:
                    cuts.add(point)
                    sources[point] = "pin"

            ordered = sorted(cuts)
            for start, end in zip(ordered, ordered[1:]):
                if horizontal:
                    segment = [[float(start), float(fixed)], [float(end), float(fixed)]]
                else:
                    segment = [[float(fixed), float(start)], [float(fixed), float(end)]]
                out.append((segment, sources.get(start, "junction")))
    return out


def junction_dots(mask, horizontal_runs, vertical_runs, dot_quadrant_min=8):
    """Interior X crossings that carry a junction dot -> explicit connect/disconnect.

    ``cut_runs`` splits a run at every crossing, so by the time the topology kernel
    sees the pieces, an interior X crossing has become a shared *endpoint*. The
    kernel's documented rule -- "an unmarked interior X crossing is never merged"
    (``topology.build_graph``) -- can then no longer fire, and every crossing is
    merged. This restores the missing half of that decision: at each interior
    crossing of an h-run and a v-run, measure the ink in the four quadrants
    *outside* both strokes' normal width. A drawn junction dot puts ink there; a
    plain cross does not.

    The measure is ``vision.extract_wires``'s, kept identical on purpose so the two
    wire paths decide crossings the same way. Measured on the official ten: of 169
    interior crossings, the 8 that ground truth draws as a *cross* (two different
    nets) all score 0, and 159 of the 160 it draws as a *join* (one net, a dot)
    score >= 8 -- the separation is not delicate.

    Returns ``[{"point": [x, y], "connected": bool}, ...]``. A crossing with
    quadrant ink below the dot threshold is explicitly disconnected. Leaving
    it undecided would turn into a false join after ``cut_runs`` creates shared
    endpoints, even when the few quadrant pixels are only antialiasing noise.
    """
    require(dot_quadrant_min >= 1, "dot_quadrant_min 至少为 1")
    if not horizontal_runs or not vertical_runs:
        return []
    out = []
    for hr in horizontal_runs:
        hx1, hy, hx2 = hr["a"], hr["fixed"], hr["b"]
        for vr in vertical_runs:
            vy1, vx, vy2 = vr["a"], vr["fixed"], vr["b"]
            if not (hx1 <= vx <= hx2 and vy1 <= hy <= vy2):
                continue
            # Endpoints make T joins; only interior X crossings need dot disambiguation.
            if min(vx - hx1, hx2 - vx, hy - vy1, vy2 - hy) < 3:
                continue
            stroke_h = max(1, hr["thickness"])
            stroke_v = max(1, vr["thickness"])
            radius = max(4, int(math.ceil(max(stroke_h, stroke_v) * 2.5)))
            cx, cy = int(round(vx)), int(round(hy))
            x1, x2 = max(0, cx - radius), min(mask.shape[1], cx + radius + 1)
            y1, y2 = max(0, cy - radius), min(mask.shape[0], cy + radius + 1)
            if x2 <= x1 or y2 <= y1:
                continue
            yy, xx = np.mgrid[y1:y2, x1:x2]
            # A plain + intersection also grows in distance-transform radius.
            # Measure foreground in the quadrants OUTSIDE both normal-width strips instead.
            outside_strips = ((np.abs(xx - cx) > stroke_v / 2 + 0.5)
                              & (np.abs(yy - cy) > stroke_h / 2 + 0.5))
            area = int((mask[y1:y2, x1:x2].astype(bool) & outside_strips).sum())
            if area >= dot_quadrant_min:
                out.append({"point": [float(cx), float(cy)], "connected": True})
            else:
                out.append({"point": [float(cx), float(cy)], "connected": False})
    return out


def diagonal_segments(mask, min_length=DEFAULT_MIN_LENGTH,
                      max_thickness=DEFAULT_MAX_THICKNESS):
    """Extract 45-degree strokes.

    The axis-aligned run machinery is blind to these, and 52 of the 831 official
    edges are not axis aligned (29 at ~45 degrees). Method: open the mask with a
    diagonal structuring element, so only strokes that survive a diagonal run of
    ``min_length`` remain, then read the resulting connected components as
    single segments.

    This is deliberately conservative. A diagonal element also survives on a
    staircase approximation of a thick axis-aligned line, so the caller should
    keep the axis-aligned segments and treat these as *additional* candidates;
    duplicates lose the match to the axis-aligned original only if they are
    geometrically identical, in which case the cardinality is unaffected.
    """
    require(min_length >= 3, "min_length 至少为 3")
    size = int(min_length)
    kernel = np.eye(size, dtype=np.uint8)
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mirrored = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel[:, ::-1])
    diagonal = (opened | mirrored).astype(np.uint8)
    if not diagonal.any():
        return []

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(diagonal, 8)
    # A 45-degree stroke of length L has a **bounding box** of L/sqrt(2), not L.
    # Testing ``max(width, height) >= min_length`` therefore rejects every real
    # diagonal and made this function a silent no-op: ``diagonals: true`` and
    # ``false`` produced byte-identical scores on all ten official cases, which is
    # how the bug was found. The extent test has to be scaled.
    extent_min = min_length / math.sqrt(2.0)
    out = []
    for index in range(1, count):
        x, y, width, height, area = (int(stats[index][i]) for i in range(5))
        if area < min_length:
            continue
        # A 45-degree stroke's bounding box is close to square; a staircase of an
        # axis-aligned line is extremely elongated. Reject the elongated ones so
        # this stage cannot duplicate the axis-aligned output.
        if max(width, height) > 2.5 * max(1, min(width, height)):
            continue
        if max(width, height) < extent_min:
            continue
        out.append([(float(x), float(y)), (float(x + width - 1), float(y + height - 1))])
    return out


def _neutral_frame_boundary(neutral_ink, box, min_extent):
    """Require substantial neutral stroke support on every side of a large frame."""
    a, b, c, d = map(round, box)
    height, width = neutral_ink.shape
    if not (2 <= a < c < width - 2 and 2 <= b < d < height - 2) or min(c-a, d-b) < min_extent:
        return False
    sides = (
        neutral_ink[b-2:b+3, a:c+1].any(axis=0),
        neutral_ink[d-2:d+3, a:c+1].any(axis=0),
        neutral_ink[b:d+1, a-2:a+3].any(axis=1),
        neutral_ink[b:d+1, c-2:c+3].any(axis=1),
    )
    return all(side.mean() >= .97 for side in sides)


def stroke_mask(rgb, texts=(), boxes=(), ink_threshold=DEFAULT_INK_THRESHOLD,
                text_pad=DEFAULT_TEXT_PAD, min_length=DEFAULT_MIN_LENGTH,
                max_thickness=DEFAULT_MAX_THICKNESS, remove_text=True,
                box_pad=3.0, box_clear_min_extent=None, observed_wire_mask=None,
                preserve_neutral_frame_green=False):
    """Wire mask: background-relative ink, minus text, minus symbol bodies.

    ``remove_text=False`` is the **correct** setting for the wire stage and it is
    not obvious. Text removal exists for the *detector*, where a glyph fragment
    would otherwise be clustered into a symbol. Here it actively hurts: a label
    sitting on a wire punches a ~20 px hole, so one ground-truth edge comes back
    as two runs and then as several segments, which is pure `NetLineF1` false
    positives. Glyph strokes are 5-15 px and ``min_length`` is 60, so the
    run-length filter already rejects them without help.

    ``boxes`` are component boxes to clear, and two details are **not optional in
    practice**:

    * ``box_pad`` -- measured on official case 1, an IC rectangle outline is thin
      (1-2 px) and long (352-762 px), so it passes both the length and the
      thickness filter and is the single largest source of spurious segments:
      53 of that case's 72. Clearing the ground-truth box without a pad left the
      outline's outer 2 px alive and removed almost nothing, because the
      ground-truth box is drawn a couple of pixels *inside* the stroke it
      describes. Measured effect of a 3 px pad: precision 0.767 -> 0.900,
      spurious 429 -> 87.
    * ``box_clear_min_extent`` -- only clear a box whose **longer** side reaches
      ``min_length``. A box that small cannot produce a run the length filter
      would keep, so clearing it buys nothing and can only *hurt*, by cutting a
      wire that merely passes through the symbol. A passive's nominal footprint
      is 16x20; an IC is 352x762. The separation is three orders of magnitude, so
      the rule is not delicate.
    """
    from .segment import ink_mask, text_mask

    if box_clear_min_extent is None:
        box_clear_min_extent = float(min_length)
    ink = ink_mask(rgb, ink_threshold)
    if preserve_neutral_frame_green:
        values = rgb.astype(np.int16)
        neutral_ink = ink.astype(bool) & (np.ptp(values, axis=2) <= 8)
        green = (values[:, :, 1] > values[:, :, 0] + 25) & (values[:, :, 1] > values[:, :, 2] + 25)
    if observed_wire_mask is not None:
        require(isinstance(observed_wire_mask, np.ndarray) and
                observed_wire_mask.shape == ink.shape and
                observed_wire_mask.dtype in (np.dtype('uint8'), np.dtype('bool')) and
                np.isin(observed_wire_mask, (0, 1)).all(), 'Invalid observed wire mask')
        require(not np.any(observed_wire_mask.astype(bool) & ~ink.astype(bool)),
                'Observed wire mask cannot add unobserved ink')
        ink = observed_wire_mask.astype(np.uint8).copy()
    if remove_text:
        holes = text_mask(ink.shape, texts, text_pad)
    else:
        holes = np.zeros(ink.shape, dtype=np.uint8)
    height, width = ink.shape
    cleared = 0
    for box in boxes or ():
        x1, y1, x2, y2 = [float(v) for v in box]
        if max(x2 - x1, y2 - y1) < box_clear_min_extent:
            continue
        x1 = max(0, int(math.floor(x1 - box_pad)))
        y1 = max(0, int(math.floor(y1 - box_pad)))
        x2 = min(width, int(math.ceil(x2 + box_pad)))
        y2 = min(height, int(math.ceil(y2 + box_pad)))
        if x2 > x1 and y2 > y1:
            if preserve_neutral_frame_green and _neutral_frame_boundary(neutral_ink, box, min_length):
                # Preserve only interior conductor-colour pixels. Other box
                # masks and text masks can still suppress them.
                blocked = np.ones((y2-y1, x2-x1), dtype=np.uint8)
                a, b, c, d = map(round, box)
                left, right = max(x1, a + 3), min(x2, c - 2)
                top, bottom = max(y1, b + 3), min(y2, d - 2)
                if left < right and top < bottom:
                    blocked[top-y1:bottom-y1, left-x1:right-x1] = ~green[top:bottom, left:right]
                holes[y1:y2, x1:x2] |= blocked
            else:
                holes[y1:y2, x1:x2] = 1
            cleared += 1
    without = (ink & (1 - holes)).astype(np.uint8)
    return without


def _anchor_bridge_supported(mask, segment):
    left = math.floor(min(p[0] for p in segment)) - 2
    top = math.floor(min(p[1] for p in segment)) - 2
    right = math.ceil(max(p[0] for p in segment)) + 3
    bottom = math.ceil(max(p[1] for p in segment)) + 3
    if left < 0 or top < 0 or right > mask.shape[1] or bottom > mask.shape[0]:
        return False
    points = [(round(x - left), round(y - top)) for x, y in segment]
    corridor = np.zeros((bottom - top, right - left), dtype=np.uint8)
    cv2.line(corridor, points[0], points[1], 1, thickness=3)
    _, labels = cv2.connectedComponents(
        ((mask[top:bottom, left:right] > 0) & (corridor > 0)).astype(np.uint8), connectivity=8)
    ends = [set(np.unique(labels[y - 1:y + 2, x - 1:x + 2])) - {0} for x, y in points]
    return len(ends[0] & ends[1]) == 1


def extract_segments(rgb, texts=(), boxes=(), pins=(), params=None, *, connectivity_anchors=(),
                     owned_regions=(), observed_wire_mask=None):
    """Full wire stage: mask -> runs -> junction-cut segments (+ diagonals).

    Returns ``{"mask", "segments", "connectors", "counts", "notes"}``. Segments are
    in **image** coordinates (top-left origin); the caller flips to the official frame.

    ``connectors`` are the pieces ``min_segment_length`` removes from ``segments``.
    They are returned **separately on purpose**: the two consumers want different
    things from the same ink.

    * ``NetLineF1`` asks "is this a drawn ground-truth edge?" -- a 5 px pin sliver
      is not, and emitting the whole dropped set costs 0.33 points (fp 264 -> 814).
    * ``NetHypergraphF1`` asks "which pins share a net?" -- there a dropped sliver
      is often the *only* thing joining a pin to its rail. A wire run that passes
      a T junction is cut into pieces, and the remainder below the junction is
      routinely shorter than ``min_segment_length`` even though it is the real
      connection. Dropping it strands the pin in a singleton net.

    So the caller keeps ``segments`` as the emitted edges and feeds ``segments +
    connectors`` to the topology kernel, which never reports a connector as a
    drawn edge.
    """
    settings = dict(params or {})
    ink_threshold = float(settings.get("ink_threshold", DEFAULT_INK_THRESHOLD))
    text_pad = int(settings.get("text_pad", DEFAULT_TEXT_PAD))
    min_length = int(settings.get("min_wire_length", DEFAULT_MIN_LENGTH))
    max_thickness = int(settings.get("max_wire_thickness", DEFAULT_MAX_THICKNESS))
    pin_perp_tol = float(settings.get("pin_perp_tol", 2.0))
    diagonals = bool(settings.get("diagonals", True))
    clear_boxes = bool(settings.get("clear_component_boxes", True))
    remove_text = bool(settings.get("remove_text", False))
    box_pad = float(settings.get("box_pad", 3.0))
    box_clear_min_extent = settings.get("box_clear_min_extent")
    preserve_neutral_frame_green = settings.get("preserve_neutral_frame_green", False)
    require(type(preserve_neutral_frame_green) is bool, "Neutral frame green preservation requires boolean opt-in")
    min_segment_length = float(settings.get("min_segment_length", 0.0))
    record_provenance = bool(settings.get("record_connector_provenance", False))
    measured_junctions=settings.get('measured_junction_strokes',False)
    require(type(measured_junctions) is bool,'Measured junction strokes require boolean opt-in')
    short_crossings=settings.get('short_crossing_verdicts',False)
    require(type(short_crossings) is bool and (not short_crossings or measured_junctions),
            'Short crossing verdicts require boolean opt-in and measured junction strokes')
    if record_provenance:
        connectivity_anchors = list(connectivity_anchors)

    require(min_length >= 3, "min_wire_length 至少为 3")
    require(max_thickness >= 1, "max_wire_thickness 至少为 1")

    mask = stroke_mask(rgb, texts, boxes if clear_boxes else (),
                       ink_threshold, text_pad, min_length, max_thickness,
                       remove_text=remove_text, box_pad=box_pad,
                       box_clear_min_extent=box_clear_min_extent,
                       observed_wire_mask=observed_wire_mask,
                       preserve_neutral_frame_green=preserve_neutral_frame_green)
    for box in owned_regions:
        require(len(box) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                      and math.isfinite(v) for v in box), "Invalid owned symbol region")
        a, b, c, d = box
        require(a < c and b < d, "Owned symbol region must have positive extent")
        x1, y1 = max(0, math.floor(a)), max(0, math.floor(b))
        x2, y2 = min(mask.shape[1], math.ceil(c)), min(mask.shape[0], math.ceil(d))
        if x1 < x2 and y1 < y2:
            mask[y1:y2, x1:x2] = 0
    horizontal = _runs(mask, True, min_length, max_thickness)
    vertical = _runs(mask, False, min_length, max_thickness)
    junctions = junction_dots(mask, horizontal, vertical,
                              int(settings.get("dot_quadrant_min", 8)))
    measured_review=None
    if measured_junctions:
        from .measured_green_junctions import observe_stroke_junctions
        measured_review=observe_stroke_junctions(mask.astype(bool),horizontal,vertical,
            int(settings.get('dot_quadrant_min',8)))
        if short_crossings:
            floor=int(settings.get('pin_lead_min',DEFAULT_PIN_LEAD_MIN))
            require(floor>=3,'Short crossing run floor must be at least 3')
            # Short runs in the mixed ink mask also include component bodies,
            # labels and pin stubs. Only independently visible green wire arms
            # may supplement the existing long-run crossing decisions.
            pixels=np.asarray(rgb).astype(np.int16)
            green=((pixels[:,:,1]>pixels[:,:,0]+25)&
                   (pixels[:,:,1]>pixels[:,:,2]+25)&mask.astype(bool))
            short_review=observe_stroke_junctions(green,
                _runs(green.astype(np.uint8),True,min(min_length,floor),max_thickness),
                _runs(green.astype(np.uint8),False,min(min_length,floor),max_thickness),
                int(settings.get('dot_quadrant_min',8)))
            existing=list(measured_review['nodes'])
            additions=[node for node in short_review['nodes'] if not any(
                math.dist(node['point'],old['point'])<=2 for old in existing)]
            measured_review['nodes']=[*existing,*additions]
            measured_review['short_green_wire_review']=short_review
        junctions=measured_review['nodes']
    cut, sources = [], {}
    disconnected = [item["point"] for item in junctions if item["connected"] is False]
    for segment, source in cut_runs(horizontal, vertical, pins, pin_perp_tol,
                                    disconnected=disconnected):
        cut.append(segment)
        sources[source] = sources.get(source, 0) + 1

    segments = list(cut)
    diagonal = diagonal_segments(mask, min_length, max_thickness) if diagonals else []
    segments.extend(diagonal)
    rails = list(segments)          # pre min_segment_length filter: the real wire geometry
    connectors = []
    if min_segment_length > 0:
        kept = []
        for segment in segments:
            length = math.hypot(segment[1][0] - segment[0][0],
                                segment[1][1] - segment[0][1])
            (kept if length >= min_segment_length else connectors).append(segment)
        segments = kept
    # Short pin leads (symbol stubs) the run filter dropped: connectivity only.
    leads = pin_lead_segments(
        mask, pins, min_length, max_thickness, rails=rails,
        floor=int(settings.get("pin_lead_min", DEFAULT_PIN_LEAD_MIN)),
        pin_tol=float(settings.get("pin_lead_tol", DEFAULT_PIN_LEAD_TOL)),
        reach_tol=float(settings.get("pin_lead_reach_tol", 2.0)),
        skip_radius=float(settings.get("pin_lead_skip_radius",
                                       settings.get("snap", 15.0))))
    connectors.extend(leads)
    anchor_leads = []
    if connectivity_anchors:
        anchors = []
        already_reachable = 0
        anchor_snap = float(settings.get("pin_lead_skip_radius", settings.get("snap", 15.0)))
        for point in connectivity_anchors:
            require(isinstance(point, (list, tuple)) and len(point) == 2 and
                    all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                        for v in point), "connectivity anchor must be a finite coordinate pair")
            point = tuple(map(float, point))
            # Unlike legacy passive leads, extra anchors must not seek a
            # farther rail when they already touch existing geometry.
            if any(_project(point, segment)[0] <= anchor_snap for segment in [*rails, *leads]):
                already_reachable += 1
                continue
            anchors.append(point)
        proposals = pin_lead_segments(
            mask, anchors, min_length, max_thickness, rails=rails,
            floor=int(settings.get("pin_lead_min", DEFAULT_PIN_LEAD_MIN)),
            pin_tol=float(settings.get("pin_lead_tol", DEFAULT_PIN_LEAD_TOL)),
            reach_tol=float(settings.get("pin_lead_reach_tol", 2.0)),
            skip_radius=float(settings.get("pin_lead_skip_radius", settings.get("snap", 15.0))))

        def key(segment):
            return tuple(sorted(tuple(p) for p in segment))

        seen = {key(segment) for segment in connectors}
        for segment in proposals:
            if key(segment) in seen:
                continue
            if any(_project(tuple(point), segment)[0] <= 2 for point in disconnected):
                continue
            if not _anchor_bridge_supported(mask, segment):
                continue
            anchor_leads.append(segment)
            seen.add(key(segment))
        connectors.extend(anchor_leads)

    result = {
        "mask": mask,
        "segments": segments,
        "connectors": connectors,
        "junctions": junctions,
        "counts": {
            "horizontal_runs": len(horizontal),
            "vertical_runs": len(vertical),
            "axis_segments": len(cut),
            "diagonal_segments": len(diagonal),
            "kept_segments": len(segments),
            "dropped_short_segments": len(connectors) - len(leads) - len(anchor_leads),
            "pin_lead_segments": len(leads) + len(anchor_leads),
            **({"connectivity_anchor_leads": len(anchor_leads),
                "connectivity_anchor_already_reachable": already_reachable} if connectivity_anchors else {}),
            "junction_dots": len(junctions),
            "junction_connected": sum(1 for j in junctions if j["connected"]),
        },
        "cut_sources": sources,
        "remove_text": remove_text,
        "notes": [
            "Axis-aligned + 45-degree strokes only; no arbitrary angles",
            f"min_wire_length={min_length}px is the wire/capacitor-plate discriminator "
            "and is calibrated to the official drawing scale",
            f"max_wire_thickness={max_thickness}px separates a 3-4px wire from the "
            "5px plate and the 8px resistor body",
            "junction_dots restores the dot/no-dot decision that cutting at crossings "
            "would otherwise erase (see wire.junction_dots)",
        ],
    }
    if measured_review is not None:
        result['measured_junction_review']=measured_review
    if record_provenance:
        filtered_count = len(connectors) - len(leads) - len(anchor_leads)
        provenance = []
        for index, segment in enumerate(connectors):
            row = {"index": index,
                   "segment": [[float(x), float(y)] for x, y in segment]}
            if index < filtered_count:
                row["kind"] = "filtered_wire_segment"
                row["rail_indices"] = [i for i, rail in enumerate(rails) if rail == segment]
            elif index < filtered_count + len(leads):
                row["kind"] = "pin_lead"
                row["pin_indices"] = [i for i, point in enumerate(pins)
                                      if math.dist(point, segment[0]) <= 1e-7]
            else:
                row["kind"] = "connectivity_anchor"
                row["anchor_indices"] = [i for i, point in enumerate(connectivity_anchors)
                                         if math.dist(point, segment[0]) <= 1e-7]
            provenance.append(row)
        result["connector_provenance"] = provenance
    return result
