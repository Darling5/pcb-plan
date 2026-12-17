"""Morphology-based symbol segmentation with OCR designator anchoring.

Why this module exists
----------------------
``vision.TemplateDetector`` matches raster glyph templates. The official material
ships ``BoxICLibrary_200cases.json`` — 360 part numbers with pin tables but **no
raster images** — so there is nothing to match against. What the official sheets
*do* provide is a rigid drawing convention, and that convention is enough.

Two facts drive the whole design, both measured on the ten official cases
(see ``docs/数据集与坐标标定.md`` §12):

1. **The GT component box is a nominal footprint, not the ink extent.**
   A capacitor's two plates are drawn 48 px wide, but its GT ``bbox`` is a 16x20
   box centred on the symbol origin. Emitting the ink bounding box is therefore
   wrong by ~20 px on every side — exactly at the grader's ``bbox_tol``. The
   detector must emit ``centre +- footprint/2``.

2. **The symbol centre is the pin-axis midpoint.**
   For every 2-pin passive in all ten cases the GT box centre equals the midpoint
   of the two GT pin tips, and the tips are 40 px apart. So the box centre is a
   point *on the wire*, which is what makes it findable without ever locating a
   pin.

Consequences
------------
* Type is a **two-table** affair, and keeping the two apart is the point.
  ``DESIGNATOR_TYPES`` is the *vocabulary*: a designator prefix maps 1:1 onto the
  official ``type`` code (``C``->c, ``R``->r, ``U``/``IC``/``USB``->box, ``L``->l,
  ``LED``->led, ``D``->d, ``SW``/``S``->switch, ``TP``->pin, …), matched
  case-insensitively. ``EMITTABLE_TYPES`` is the *emission gate*: the types this
  module can actually turn into a component -- those with a measured
  ``NOMINAL_FOOTPRINT`` row, plus ``box`` (rectangle-anchored, never looks up a
  footprint). A designator whose type is in the vocabulary but not in the gate is
  **recognised and dropped**, never emitted wrong. Splitting the two is what makes
  the vocabulary completable: while one table served both jobs, a prefix could
  only be listed if its type was emittable, so completing the vocabulary was
  impossible by construction. See ``DESIGNATOR_TYPES`` for the prefixes that are
  still missing and the measurement that shows why they cannot be added.
* Orientation is free: the pin axis is vertical or horizontal, and the footprint
  follows it (``c`` is 16x20 when the axis is vertical, 20x16 when horizontal).
  The axis is read off the designator offset, except for the inductor, whose coil
  is drawn *along* the axis and is read off the body's elongation instead
  (:data:`BODY_AXIS_TYPES`).
* The designator *is* the dictionary key in ``eval_components``, so a component
  whose designator cannot be read is worth nothing. Blobs with no anchor are
  dropped rather than emitted under a placeholder id: a wrong id adds an FP and
  cannot recover the FN, so reporting is strictly worse than omitting.

Limitations (honest)
--------------------
* ``\u2205<number>`` power symbols stay undetected by design — 107 of 254 components
  in the official ten. The visible text repeats (``GND``/``3.3V``) and the
  numbering is neither x- nor y-monotone, so it is not recoverable from pixels.
* Pin tips for 2-pin devices are derived from the symbol centre, never detected:
  the drawing shows one continuous wire through the symbol. That is exact for
  ``c``/``r``/``l`` (the centre is the midpoint of the tips and ``pin_1`` is the
  lower/left end), but the *ordering* of ``d``/``led`` pins follows the drawn
  mirroring, which this module reads off the axis alone — 5 devices in the
  official ten, of which the three LEDs are right and the three diodes are 2:1.
* IC pin stubs are short and stick out of the body by 1-22 px depending on the
  part, so they are not derivable from the rectangle and are left empty. 138 of
  the 495 official pins are IC pins.
* The ``min_wire_length`` default of 60 px is calibrated against the official
  drawing scale (pin span 40 px, capacitor plate 48 px). A sheet drawn at a
  different scale must be re-measured, not assumed.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np

from .io_utils import require

#: Nominal symbol footprints, keyed by official ``type`` then by pin-axis
#: orientation (``v`` = vertical axis, ``h`` = horizontal). Values are ``(w, h)``
#: in pixels, measured as ``bbox[2]-bbox[0]`` / ``bbox[3]-bbox[1]`` over the ten
#: official cases. These are the *declared* symbol boxes, which the renderer draws
#: wider (see module docstring).
NOMINAL_FOOTPRINT = {
    "c": {"v": (16.0, 20.0), "h": (20.0, 16.0)},
    "r": {"v": (8.0, 20.0), "h": (20.0, 8.0)},
    "d": {"v": (14.0, 20.0), "h": (20.0, 14.0)},
    "led": {"v": (14.0, 20.0), "h": (20.0, 14.0)},
    "l": {"v": (6.0, 34.0), "h": (34.0, 6.0)},
    "gnd": {"v": (20.0, 19.0), "h": (19.0, 20.0)},
    "v": {"v": (10.0, 10.0), "h": (10.0, 10.0)},
}

# Output-only boxes can follow the sheet's symbol scale without affecting the
# small boxes used to clear component ink from the wire mask.
SCALED_FOOTPRINT = {
    "c": {"v": (34.0, 42.0), "h": (42.0, 34.0)},
    "r": {"v": (16.0, 40.0), "h": (40.0, 16.0)},
    "l": {"v": (11.0, 68.0), "h": (68.0, 11.0)},
}


def sheet_symbol_scale(pairs):
    lengths = []
    for text, cluster in pairs:
        if classify_designator(text["text"]) != "c":
            continue
        box = cluster["bbox"]
        small, large = sorted((box[2] - box[0], box[3] - box[1]))
        plate = large if small < 20 else small
        if 22 <= plate <= 75:
            lengths.append(plate)
    if len(lengths) < 2:
        return 1.0
    return float(np.clip(np.median(lengths) / 34.0, 0.8, 1.6))


#: Types the detector can actually turn into a component: a type with a measured
#: ``NOMINAL_FOOTPRINT`` row, or ``box`` (a detected rectangle *is* the symbol, so
#: no footprint lookup happens). ``__call__`` filters on this; a designator whose
#: type is in ``DESIGNATOR_TYPES`` but not here is recognised and dropped.
EMITTABLE_TYPES = frozenset(NOMINAL_FOOTPRINT) | {"box"}

#: Official types whose code *is* decidable from the designator alone, but for
#: which the official material ships no footprint -- so a detection cannot be
#: turned into a component and the prefix stays out of ``DESIGNATOR_TYPES``'
#: emittable groups. Measured (``tmp/diag_type_vocab_blocker.py`` §3): the raw
#: proxy ``location`` is **not** the nominal box -- a capacitor's raw median is
#: 28x29 px against a nominal 16x20, spread 7..88 -- so it cannot stand in.
FOOTPRINT_BLOCKED_TYPES = frozenset({"switch", "pin", "mosfet"})

#: Designator prefix -> official type code. **Longest prefix first** (a same-length
#: order is free; a shorter prefix must never shadow a longer one): ``LED5`` must
#: not be read as ``L`` (inductor), ``RSENSE2`` not as ``RS``/``R``, ``USB1`` not
#: as ``US``/``U``.
#:
#: Matching is **case-insensitive** (see :func:`classify_designator`), so entries
#: that differ only in case are the same entry and appear once (``CvC`` == ``CVC``).
#:
#: **This is the vocabulary, not the emission allowlist.** A prefix belongs here
#: as soon as its *type* is decidable from the string alone; whether the detector
#: can emit that type is a separate question, answered by ``EMITTABLE_TYPES``. The
#: split is what makes the vocabulary completable -- while one table served both
#: jobs, a prefix could only be listed if its type was emittable, so completion
#: was impossible by construction. The last group below is vocabulary-only.
#:
#: Three emittable groups, and the split between them is the whole design:
#:
#: 1. **Emittable** -- the type has a measured ``NOMINAL_FOOTPRINT`` row (``c``/
#:    ``r``/``l``/``d``/``led``) or is ``box`` (rectangle-anchored, never looks up a
#:    footprint). These are the only prefixes that can produce a component.
#: 2. The R/C "family" prefixes (``RSENSE``/``RREF``/``CF``/``CY``/…) are here
#:    because a real schematic writes a resistor ``RC7``/``RREF1`` and a capacitor
#:    ``Cf1``; the key is still ``letters+digits``, it is just that the letters are
#:    more than one. They land on ``r``/``c``, whose footprints *are* measured, so
#:    they are group 1 in effect.
#: 3. The ``box`` family (``OUT``/``XD``/``INT``/…) likewise: these are ICs whose
#:    designator is not ``U``. ``box`` is safe for the reason above.
#:
#: **Vocabulary-only group** (``switch``/``pin``/``mosfet``). The type *is*
#: decidable from the prefix, but the official material ships no footprint for it,
#: so ``EMITTABLE_TYPES`` keeps it out and ``__call__`` drops the designator. It is
#: listed anyway: a classifier that recognises ``SW1`` is strictly more useful than
#: one that does not, and the day a footprint arrives the emission turns on by
#: adding a ``NOMINAL_FOOTPRINT`` row and nothing else.
#:
#: **What is deliberately absent, and why (blocker 1', HANDOFF §7).** No prefix is
#: listed for ``bjt``/``crystal``/``amp``/``fuse``/… Two independent blockers, both
#: measured (``tmp/diag_type_vocab_blocker.py`` §1-§3):
#:
#: * **The pin-count / polarity half of blocker 1' is CLOSED (2026-09-30).** The
#:   official vocabulary shrank from **41 to 34** types: ``crystal_2pin``/``3pin``/
#:   ``4pin`` collapsed to ``crystal``, ``amp_3pin``/``5pin`` to ``amp``, and
#:   ``bjt_pnp``/``mosfet_pnp`` were dropped. The official Q&A answers the question
#:   directly -- "参考提供的 type_list，以其为准。**type_list 已更新**" (数据 #4) --
#:   so there is *no* pin-count or polarity rule to learn: write ``crystal``/
#:   ``amp``/``bjt``/``mosfet``. The 34-type table lives in ``tools/constraints.py``
#:   (``OFFICIAL_TYPES``, C5-15).
#: * **Ambiguity, irreducible from the string.** ``Q`` is BJT **33** and MOSFET
#:   **33** -- a perfect split -- and both are 3-pin (51/68 vs 56/72), so neither
#:   the prefix nor the pin count separates them. ``X`` is Crystal 33 / Box 3 and
#:   ``Y`` is Crystal 8 / Box 1. ``U`` is already mapped to ``box``, which is
#:   exactly why 36 ``amp`` + 4 BJT/MOSFET components come out misclassified --
#:   the price of the best available guess, not a bug. For ``Q`` any single choice
#:   is a coin flip that also removes the component from the value pool.
#: * **No footprint** -- the *binding* blocker for ``X``/``Y`` and for the
#:   vocabulary-only group. ``__call__`` builds a footprint as ``centre ± size/2``.
#:   The official symbol library was never shipped, and the raw proxy box is **not**
#:   a substitute: a capacitor's raw median is 28x29 px against a nominal 16x20,
#:   with a 7..88 spread (§3). Emitting the ink bounding box instead was measured
#:   against the official ten and **fails**: max-coord error is 20-47 px median
#:   (``c`` 47, ``r`` 28, ``gnd`` 28) with 0-50 % inside the 20 px tolerance.
#:   Emitting anyway turns an FN into an FP *and* an FN, which is strictly worse
#:   (``fp`` and ``fn`` both enter the F1 denominator). So the component is dropped,
#:   and ``tools/robustness_sweep.py`` counts it as *unmapped*.
#:
#: Nothing is added speculatively: an ``A`` prefix would swallow a part number
#: (``AMS1117`` would classify as a designator, and that string is ``U3``'s ``Name``).
DESIGNATOR_TYPES = (
    # --- emittable: 2-pin passives, diodes, LEDs (footprint measured) -----------
    ("RSENSE", "r"),
    ("CCLAMP", "c"),
    ("CSPA", "c"),
    ("CSPC", "c"),
    ("RREF", "r"),
    ("RTMP", "r"),
    ("COMP", "c"),
    ("RVC", "r"),
    ("CVC", "c"),
    ("CRB", "c"),
    ("LED", "led"),
    ("RES", "r"),
    ("CF", "c"),
    ("CY", "c"),
    ("CV", "c"),
    ("RC", "r"),
    ("RT", "r"),
    ("RP", "r"),
    ("RV", "r"),
    ("RS", "r"),
    ("C", "c"),
    ("R", "r"),
    ("L", "l"),
    ("D", "d"),
    # --- emittable: ICs, rectangle-anchored (no footprint lookup) ---------------
    ("INTVCC", "box"),
    ("XOSC", "box"),
    ("USBC", "box"),
    ("IDEM", "box"),
    ("XSC", "box"),
    ("XOU", "box"),
    ("USH", "box"),
    ("OUT", "box"),
    ("USB", "box"),
    ("INT", "box"),
    ("XD", "box"),
    ("XB", "box"),
    ("XL", "box"),
    ("US", "box"),
    ("UT", "box"),
    ("IP", "box"),
    ("IR", "box"),
    ("OO", "box"),
    ("IC", "box"),
    ("U", "box"),
    ("O", "box"),
    ("H", "box"),
    # --- vocabulary only: type decidable from the prefix, no footprint shipped ---
    # Evidence (Dataset300, ``tmp/diag_type_vocab_blocker.py`` §2): SW 51/51 and
    # S 17/17 land on ``Switch`` and on nothing else; TP 53/53 on ``PIN``; QP 1/1
    # on ``MOSFET``. ``Q`` itself is *not* here -- see the docstring.
    ("SW", "switch"),
    ("TP", "pin"),
    ("QP", "mosfet"),
    ("S", "switch"),
)

#: Every type the vocabulary can name is either emittable or documented as
#: footprint-blocked. This guards the two-table split: a new prefix whose type is
#: neither would otherwise be dropped by ``__call__`` with no trace of why.
assert ({type_code for _prefix, type_code in DESIGNATOR_TYPES}
        <= EMITTABLE_TYPES | FOOTPRINT_BLOCKED_TYPES), \
    "词表里有既不可发、又未标注 footprint 阻塞的 type"

#: Types whose ``Name``/``value`` field the grader compares, and which field.
#: Mirrors ``evaluate.text_rule_for`` so the detector can decide what to bind.
TEXT_FIELD = {"box": "name", "led": "name", "d": "name",
              "c": "value", "r": "value", "l": "value"}

#: ``U`` designators carry a part number; ``C``/``R`` carry a value string.
#: A pure integer is a pin number or a pad index, never a value.
VALUE_LIKE = re.compile(r"^(?=.*[0-9])(?:.*[A-Za-z\u00b5\u03bc.]).*$")

# Keep the OCR spelling; this recognises a role, not a normalised resistance.
RESISTANCE_VALUE = re.compile(
    r"(?:[0-9]+(?:\.[0-9]+)?(?:[RrKkMm](?:\s*\u03a9)?|ohm|Ohm|OHM|\s*\u03a9)?"
    r"|[0-9]+[RrKkMm][0-9]+(?:\s*\u03a9)?)")


def is_resistance_value(raw):
    return RESISTANCE_VALUE.fullmatch(raw.strip()) is not None


def _numeric_resistor_owner(detection, text, detections):
    """Require a unique nearby designator, outside bodies and IC pin rings."""
    box = text["bbox"]
    height = box[3] - box[1]
    if height <= 0:
        return False
    cx = (box[0] + box[2]) / 2
    label = detection["text_anchor"]["bbox"]
    if (_gap(label, box) > 2 * height or
            abs(cx - (label[0] + label[2]) / 2) >
            (label[2] - label[0]) / 2 + height):
        return False
    own_gap = _gap(label, box)
    for other in detections:
        body = other["bbox"]
        pad = 2 * height if other["type"] == "box" else 0
        expanded = [body[0] - pad, body[1] - pad,
                    body[2] + pad, body[3] + pad]
        if _gap(expanded, box) == 0:
            return False
        if other is not detection:
            other_label = other.get("text_anchor", {}).get("bbox")
            if other_label is not None and _gap(other_label, box) <= own_gap:
                return False
    return True
DESIGNATOR_LIKE = re.compile(r"^[A-Za-z]+[0-9]+[A-Za-z]?$")

#: ``split_designator`` 用的切分式：**只在串首**匹配「字母 + 数字（+ 单个字母）」，
#: 后面允许跟一段尾巴。窄是有意的 —— 见 ``split_designator`` 的 docstring。
DESIGNATOR_SPLIT = re.compile(r"^([A-Za-z]+[0-9]+[A-Za-z]?)\b\s*(.*)$")
JOINED_DECIMAL_VALUE = re.compile(
    r"^([A-Za-z]+[0-9]+)([0-9]+\.[0-9]+[A-Za-z\u00b5\u03bc\u03a9]+)$")

#: Pins of a 2-pin passive sit this far from the symbol centre, along the pin axis.
#: The tips are therefore 40 px apart, which is the measured span of all 125
#: official 2-pin devices.
PASSIVE_PIN_OFFSET = 20.0


def capacitor_plate_pin_offset(plate):
    length = (plate["bbox"][2] - plate["bbox"][0]
              if plate["orientation"] == "v" else
              plate["bbox"][3] - plate["bbox"][1])
    return 1.2 * length if length >= 40 else PASSIVE_PIN_OFFSET


def tile_binding_credible(item):
    anchor = item["text_anchor"]
    if anchor.get("source") != "tile":
        return True
    box, label = item["bbox"], anchor["bbox"]
    if anchor.get('measured_reference_confirmation'):
        from .small_reference_words import confirmed_reference_score
        if confirmed_reference_score(anchor) is not None:
            # Keep the original OCR record, but use the measured
            # glyph bounds rather than its generous tile box for overlap.
            label = anchor['measured_reference_confirmation']['bbox']
    centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    label_centre = ((label[0] + label[2]) / 2, (label[1] + label[3]) / 2)
    overlap = (max(0, min(box[2], label[2]) - max(box[0], label[0])) *
               max(0, min(box[3], label[3]) - max(box[1], label[1])))
    area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    return math.dist(centre, label_centre) <= 70 and overlap / area < 0.15

#: Pin names for a 2-pin device, in ``pin_1``/``pin_2`` order. Passives are
#: numbered; diodes and LEDs are named by electrode (``K`` cathode, ``A`` anode).
PASSIVE_PIN_NAMES = {
    "c": ("1", "2"),
    "r": ("1", "2"),
    "l": ("1", "2"),
    "d": ("K", "A"),
    "led": ("K", "A"),
}

#: Types whose ``pin_1`` sits on the **far** end of a horizontal pin axis. Every
#: type puts ``pin_1`` on the lower end of a vertical axis, but the LED is drawn
#: mirrored and puts ``pin_1`` on the *right* end of a horizontal one. Measured:
#: ``led`` horizontal is 3/3 right; ``c``/``r``/``l`` horizontal is 22/22 left.
PIN1_ON_RIGHT = ("led",)

#: Types whose two pins are **not** interchangeable: the drawn symbol carries a
#: bar at the cathode, and the official numbering makes ``pin_1`` the cathode
#: (``PASSIVE_PIN_NAMES`` names them ``K``/``A``). For these the order is read
#: off the ink -- see :func:`cathode_sign` -- and only falls back to the axis
#: convention above when the bar cannot be found. A diode is drawn with the
#: triangle apex *on* the bar, so the symbol is mirror-symmetric in outline and
#: the axis alone cannot tell the two ends apart: two of the three official
#: diodes (``case7``/``case10``) are drawn the other way round from ``case3``.
POLARISED_TYPES = ("d", "led")

#: Half-window (px) used to read the cathode bar: first along the pin axis, then
#: across it. Along-axis 16 reaches the bar and base (which sit ~10 px either
#: side of the centre) but not a neighbouring symbol's stroke; across-axis 22
#: covers the ~30 px bar with margin.
CATHODE_HALF_ALONG = 16.0
CATHODE_HALF_ACROSS = 22.0

#: A bar or a triangle base is a *solid* stroke: at least this wide and this
#: dense (ink pixels / width). The wire through the symbol is 3 px wide (fails
#: the width test); the triangle's two sides put ~6 px of ink across a ~25 px row
#: (fails the density test); an LED's emission arrows are diagonal, so also
#: sparse. Only the bar and the base pass both.
CATHODE_BAND_MIN_WIDTH = 12
CATHODE_BAND_MIN_DENSITY = 0.6

#: A band must straddle the pin axis. A neighbouring symbol's plate can fall in
#: the window; its stroke is centred ~20 px to one side, this rejects it.
CATHODE_BAND_MAX_OFFSET = 10.0


def cathode_sign(mask, centre, axis):
    """``+1`` / ``-1``: which end of the pin axis carries the cathode bar.

    ``+1`` is the positive image direction along the axis (down for ``"v"``,
    right for ``"h"``), ``-1`` the other, ``0`` when the bar cannot be read (the
    caller then keeps the axis convention).

    The symbol is a triangle whose apex touches the bar, so the bar sits at the
    **narrow** end. Two solid strokes flank the triangle -- the bar and the base
    -- and the one beside the narrower row is the bar.
    """
    cx, cy = float(centre[0]), float(centre[1])
    height, width = mask.shape[:2]
    vertical = axis == "v"
    span = height if vertical else width
    cross = width if vertical else height
    along_lo = max(0, int((cy if vertical else cx) - CATHODE_HALF_ALONG))
    along_hi = min(span, int((cy if vertical else cx) + CATHODE_HALF_ALONG) + 1)
    cross_lo = max(0, int((cx if vertical else cy) - CATHODE_HALF_ACROSS))
    cross_hi = min(cross, int((cx if vertical else cy) + CATHODE_HALF_ACROSS) + 1)
    if along_hi - along_lo < 4 or cross_hi - cross_lo < 4:
        return 0

    def line_extent(index):
        line = mask[index, cross_lo:cross_hi] if vertical else mask[cross_lo:cross_hi, index]
        xs = np.nonzero(line)[0]
        if xs.size == 0:
            return 0, 0.0, 0.0
        low, high = int(xs.min()), int(xs.max())
        width_px = high - low + 1
        return width_px, float(xs.size) / float(width_px), (low + high) / 2.0 - (cross_hi - cross_lo) / 2.0

    bands = []
    for index in range(along_lo, along_hi):
        extent, density, offset = line_extent(index)
        if (extent >= CATHODE_BAND_MIN_WIDTH and density >= CATHODE_BAND_MIN_DENSITY
                and abs(offset) <= CATHODE_BAND_MAX_OFFSET):
            if bands and index - bands[-1][-1] <= 1:
                bands[-1].append(index)
            else:
                bands.append([index])
    if len(bands) != 2:
        return 0
    low_band, high_band = bands[0], bands[-1]
    inside_low = min(along_hi - 1, low_band[-1] + 3)
    inside_high = max(along_lo, high_band[0] - 3)
    width_low = line_extent(inside_low)[0]
    width_high = line_extent(inside_high)[0]
    if width_low == width_high:
        return 0
    # Wider triangle at the low-index end ⇒ the base is there and the bar is at
    # the high-index end (positive image direction).
    return +1 if width_low > width_high else -1


def passive_pin_points(centre, axis, type_code, offset=PASSIVE_PIN_OFFSET, cathode_sign=None):
    """``(pin_1, pin_2)`` as image-coordinate ``(x, y)`` pairs.

    The symbol centre is exactly the midpoint of the two tips — true for all 125
    official 2-pin devices with zero exceptions — which is why the tips are
    derived rather than detected. The drawing runs one continuous wire straight
    through a passive, so there is no ink feature at a pin tip to detect anyway.

    ``cathode_sign`` (+1/-1 along the axis) forces ``pin_1`` onto the cathode end
    for a polarised device; ``None`` keeps the axis convention. For a symmetric
    passive the sign is ignored, so a misread bar cannot renumber a capacitor.
    """
    x, y = float(centre[0]), float(centre[1])
    if axis == "v":
        ends = {+1: (x, y + offset), -1: (x, y - offset)}
        default = +1                                  # pin_1 is the lower end
    else:
        ends = {+1: (x + offset, y), -1: (x - offset, y)}
        default = +1 if type_code in PIN1_ON_RIGHT else -1
    first = default if (cathode_sign is None or type_code not in POLARISED_TYPES) else cathode_sign
    return ends[first], ends[-first]


def synthesize_passive_pins(centre, axis, type_code, offset=PASSIVE_PIN_OFFSET,
                            cathode_sign=None):
    """``pins`` list in the shape ``pipeline._component_entries`` consumes.

    Returns ``[]`` for anything that is not a known 2-pin device, so an
    unrecognised type contributes no pins rather than wrong ones.
    """
    names = PASSIVE_PIN_NAMES.get(type_code)
    if names is None:
        return []
    first, second = passive_pin_points(centre, axis, type_code, offset, cathode_sign)
    return [{"number": "1", "name": names[0], "point": first},
            {"number": "2", "name": names[1], "point": second}]


def background_colour(rgb):
    """Modal pixel colour. Robust here because the sheet background dominates."""
    values = np.asarray(rgb).astype(np.int32)
    key = (values[:, :, 0] << 16) | (values[:, :, 1] << 8) | values[:, :, 2]
    flat = key.ravel()
    # Bincount over 2**24 bins is ~64 MB of int64; counting the distinct values
    # present is cheaper and exact.
    unique, counts = np.unique(flat, return_counts=True)
    top = int(unique[int(counts.argmax())])
    return np.array([(top >> 16) & 255, (top >> 8) & 255, top & 255], dtype=np.int32)


def ink_mask(rgb, threshold=60.0, background=None):
    """Ink = any channel further than ``threshold`` from the modal background.

    This is deliberately background-relative rather than a fixed dark cut: the
    official sheets include one pure-greyscale case and nine with red symbols, and
    a fixed luminance threshold silently loses one family or the other.
    """
    values = np.asarray(rgb).astype(np.int32)
    if background is None:
        background = background_colour(rgb)
    return (np.abs(values - background).max(axis=2) > threshold).astype(np.uint8)


def text_mask(shape, texts, pad=-2):
    """Rasterise OCR text boxes so glyphs never reach the blob stage.

    ``pad`` may be negative, and the default is. A detector's box is generous
    around the glyphs -- measured on the official sheets, an ``R2`` box reaches
    ~5 px past the glyphs on each side -- and that margin is enough to *cover the
    top edge of the resistor body sitting right below the label*, splitting the
    symbol. Sweeping the padding over the ten official cases gives a flat optimum
    at -1..-4 px (ComponentF1 0.6364) against 0.5936 at +2 px, so the exact value
    is not delicate; -6 px degrades again as glyph fragments survive.
    """
    mask = np.zeros(shape, dtype=np.uint8)
    height, width = shape
    for item in texts or ():
        x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


def _rasterise_segments(shape, segments, thickness):
    """Paint axis-aligned segments as thin bands. Returns the painted mask."""
    mask = np.zeros(shape, dtype=np.uint8)
    height, width = shape
    for segment, stroke in zip(segments, thickness):
        (x1, y1), (x2, y2) = segment
        if abs(y2 - y1) < abs(x2 - x1):          # horizontal
            y = int(round(y1))
            lo, hi = max(0, y - stroke // 2 - 1), min(height, y + stroke // 2 + 2)
            left, right = max(0, int(round(x1))), min(width, int(round(x2)) + 1)
            mask[lo:hi, left:right] = 1
        else:                                     # vertical
            x = int(round(x1))
            lo, hi = max(0, x - stroke // 2 - 1), min(width, x + stroke // 2 + 2)
            top, bottom = max(0, int(round(y1))), min(height, int(round(y2)) + 1)
            mask[top:bottom, lo:hi] = 1
    return mask


def split_wires(mask, min_length=60, max_thickness=8):
    """Separate long thin axis-aligned strokes from everything else.

    ``vision._orientation_segments`` already measures the perpendicular extent of
    every collinear group, so thinness is a filter on its output rather than a
    second morphology pass. The ``min_length`` default is what separates a
    capacitor plate (48 px) from a wire; a run-length deletion approach cannot do
    this because the plate and the wire share a row.
    """
    from .vision import _orientation_segments

    horizontal, horizontal_width = _orientation_segments(mask, True, min_length)
    vertical, vertical_width = _orientation_segments(mask, False, min_length)
    keep_h = [(s, w) for s, w in zip(horizontal, horizontal_width) if w <= max_thickness]
    keep_v = [(s, w) for s, w in zip(vertical, vertical_width) if w <= max_thickness]
    shape = mask.shape
    wire = _rasterise_segments(shape, [s for s, _ in keep_h], [w for _, w in keep_h])
    wire |= _rasterise_segments(shape, [s for s, _ in keep_v], [w for _, w in keep_v])
    horizontal_only = _rasterise_segments(shape, [s for s, _ in keep_h], [w for _, w in keep_h])
    vertical_only = _rasterise_segments(shape, [s for s, _ in keep_v], [w for _, w in keep_v])
    return {
        "wire": wire,
        "horizontal": horizontal_only,
        "vertical": vertical_only,
        "segments": [s for s, _ in keep_h] + [s for s, _ in keep_v],
        "counts": {"horizontal": len(keep_h), "vertical": len(keep_v)},
    }


def blobs_of(mask, min_area=8):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for index in range(1, count):
        area = int(stats[index][4])
        if area < min_area:
            continue
        x, y, w, h = (int(stats[index][0]), int(stats[index][1]),
                      int(stats[index][2]), int(stats[index][3]))
        out.append({"label": index, "cx": float(centroids[index][0]),
                    "cy": float(centroids[index][1]),
                    "bbox": [float(x), float(y), float(x + w), float(y + h)], "area": area})
    return out, labels


def _inside(box, container, slack=2.0):
    """Is ``box`` contained in ``container``, allowing ``slack`` px of overshoot?"""
    return (box[0] >= container[0] - slack and box[1] >= container[1] - slack
            and box[2] <= container[2] + slack and box[3] <= container[3] + slack)


def _gap(box, other):
    """Smallest edge-to-edge distance between two boxes (0 when they overlap)."""
    dx = max(box[0] - other[2], other[0] - box[2], 0.0)
    dy = max(box[1] - other[3], other[1] - box[3], 0.0)
    return math.hypot(dx, dy)


def cluster_blobs(blobs, max_gap=6.0):
    """Union-find over blob boxes: one symbol is usually several strokes.

    Measured on the official cases, a resistor drawn in the IEC style is a
    four-edged rectangle whose edges are *separate* connected components, and an
    inductor is three arcs. Clustering by centroid distance (the previous rule)
    reached the top edge but not the bottom one, 40 px away, and the resulting
    centre was a half-symbol. Clustering by **box gap** instead works because the
    four edges of one rectangle share corners: their boxes overlap even though
    their centroids are far apart. A neighbouring symbol's box does not overlap.
    """
    parent = list(range(len(blobs)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            if _gap(blobs[i]["bbox"], blobs[j]["bbox"]) <= max_gap:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    groups = {}
    for index, blob in enumerate(blobs):
        groups.setdefault(find(index), []).append(blob)
    clusters = []
    for members in groups.values():
        area = sum(m["area"] for m in members) or 1
        box = [min(m["bbox"][0] for m in members), min(m["bbox"][1] for m in members),
               max(m["bbox"][2] for m in members), max(m["bbox"][3] for m in members)]
        clusters.append({
            "bbox": box,
            "cx": sum(m["cx"] * m["area"] for m in members) / area,
            "cy": sum(m["cy"] * m["area"] for m in members) / area,
            "area": area, "members": len(members),
            "labels": [m["label"] for m in members],
        })
    return clusters


def _body_indices(residual, labels, cluster, axis, ratio):
    """Positions along ``axis`` that the symbol body occupies.

    The body is the ink that is *wider than a wire* perpendicular to the axis.
    Measured: a capacitor plate is 48 px across, a resistor body 8, an inductor
    arc 6, and a pin stub 4 — the stub being the same width as the wire it joins.
    """
    member = np.isin(labels, cluster["labels"])
    x1, y1, x2, y2 = [int(math.floor(v)) for v in cluster["bbox"]]
    patch = member[y1:y2, x1:max(x2, x1 + 1)]
    if axis == "v":
        spans = patch.any(axis=1)
        first = patch.argmax(axis=1)
        last = patch.shape[1] - 1 - patch[:, ::-1].argmax(axis=1)
    else:
        spans = patch.any(axis=0)
        first = patch.argmax(axis=0)
        last = patch.shape[0] - 1 - patch[::-1, :].argmax(axis=0)
    extent = np.where(spans, last - first + 1, 0)
    if not extent.any():
        return None
    body = np.flatnonzero(extent >= ratio * extent.max())
    return y1 + body if axis == "v" else x1 + body


def orient_from_anchor(centre, text_box, split=None, min_offset=6.0):
    """Pin axis: the direction the designator is offset from the symbol.

    A label is set *beside* a vertical symbol and *above* a horizontal one, so the
    offset points across the axis. Measured over the 121 official 2-pin devices
    whose designator OCR finds, this is **116 correct (95.9%)**. The five misses
    are all horizontal inductors, whose label sits diagonally (26 px right, 11 px
    up) so the larger component of the offset runs along the axis, not across it.
    Those five are now taken off this rule entirely and read from the body shape
    instead -- see :data:`BODY_AXIS_TYPES` -- so this function is only consulted
    for the types whose label offset *is* the reliable signal.

    This replaces reading the axis off the wire. The wire *through* a passive is
    already consumed by the wire stage, so the search window is usually empty and
    the old ``vertical >= horizontal`` comparison broke the 0-0 tie toward
    ``"v"`` — silently, for 18 of 121 devices, 8 of them wrong.

    Two alternatives were measured and rejected. Reading the axis off the cluster's
    aspect ratio is worthless: over these 121 devices the aspect ratio distribution
    is *identical* for vertical and horizontal symbols (median 3.09 both). Reading
    it off the direction the pin stubs stick out of the body scored 81%, because a
    stub is long along the axis and a capacitor plate is long across it, so no
    single one-dimensional profile isolates the body.
    """
    dx = abs((text_box[0] + text_box[2]) / 2.0 - centre[0])
    dy = abs((text_box[1] + text_box[3]) / 2.0 - centre[1])
    if max(dx, dy) < min_offset and split is not None:
        return _orient_from_wire(centre, split)[0]
    return "v" if dx >= dy else "h"


#: Types whose pin axis is read off the **symbol body's elongation** instead of
#: the designator offset, and whose centre is the cluster box centre. An inductor
#: is a coil of arcs drawn *along* its pin axis (nominal 34x6), so its ink is
#: elongated along the axis. That cannot be generalised to the other passives: a
#: capacitor's plates run *across* the axis (nominal 16x20 vertical), so its
#: elongation is **perpendicular** to the axis. Measured over the official ten,
#: the median cluster aspect (w/h) is ``l`` horizontal 6.18, ``r`` horizontal 2.33
#: / vertical 0.43, and ``c`` vertical 3.09 / horizontal 0.32 -- aligned for
#: ``l``/``r``, inverted for ``c``.
#:
#: ``orient_from_anchor`` misreads **every** horizontal inductor: its label sits
#: diagonally (26 px right, 11 px up), so ``dx > dy`` picks ``v`` for a symbol that
#: is drawn horizontally. That is 5 of the 5 official inductors, both pins each,
#: and it is the only orientation error the offset rule makes -- the other 116 of
#: 121 2-pin devices are read correctly.
#:
#: The centre comes from the cluster box rather than :func:`body_centre` because
#: ``body_centre``'s along-axis extent is the **arc pattern**: the per-column
#: vertical extent of a coil peaks at each hump (7 px) and dips between them (2 px),
#: so ``extent >= 0.75*max`` selects the *humps*, a periodic and asymmetric set
#: whose midpoint is an artefact (off by 6-26 px on the official five). The box
#: centre is the right one here because an inductor's ink -- coil **and** both
#: stubs -- runs out to the pin tips, and the tip midpoint *is* the symbol centre
#: (all five within 3.5 px).
BODY_AXIS_TYPES = ("l",)


def body_axis(bbox):
    """Pin axis from the symbol ink's elongation (``"h"`` when it is wider than tall).

    Only meaningful for :data:`BODY_AXIS_TYPES`: it assumes the body runs *along*
    the pin axis, which holds for an inductor and fails for a capacitor.
    """
    return "h" if (bbox[2] - bbox[0]) >= (bbox[3] - bbox[1]) else "v"


def body_box_centre(bbox):
    """Symbol centre as the ink cluster's box centre. See :data:`BODY_AXIS_TYPES`."""
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def body_centre(residual, labels, cluster, axis, ratio=0.75):
    """Symbol centre as ``(x, y)`` in image coordinates.

    The area centroid is biased along the pin axis, and the bias is large enough
    to matter: a symbol's **own pin stubs** run collinearly with the wire, they
    are shorter than ``min_wire_length`` so the wire stage leaves them behind,
    and whether a stub ends up 8-connected to the body is an accident of
    anti-aliasing. Measured on case 1, that accident pulls ``C152``'s centroid
    12 px up its axis -- past ``pin_tol``, so both of its pins miss.

    Taking the midpoint of the *body* along the axis removes the accident; the
    perpendicular coordinate keeps the area centroid, which has no such failure
    mode.
    """
    indices = _body_indices(residual, labels, cluster, axis, ratio)
    if indices is None or not len(indices):
        return cluster["cx"], cluster["cy"]
    middle = float(indices[0] + indices[-1]) / 2.0
    return (cluster["cx"], middle) if axis == "v" else (middle, cluster["cy"])


def find_rectangles(segments, min_side=40.0, join_tol=6.0, coverage=0.8, *, deduplicate=True,
                    closed_corners=False):
    """Closed axis-aligned rectangles from long horizontal + vertical segments.

    An IC body is drawn as a rectangle whose four edges are each longer than
    ``min_wire_length``, so the edges are consumed by the wire stage. Reassembling
    them is far more accurate than any blob heuristic: every rectangle this finds
    on the ten official cases sits within 0-7 px of its GT box.

    Two tolerances are needed, both measured rather than guessed. A strict
    "all four edges present and complete" test finds only 14 of the 21 official
    ICs, because a pin wire often runs on from a corner (so one vertical is much
    longer than the other) and an edge is often clipped where a wire crosses it
    (so one horizontal covers only ~82% of its side). So:

    * the rectangle is the **overlap** of the two vertical edges, not their union;
    * a horizontal edge may be covered by the **union** of several collinear runs.
    """
    if type(closed_corners) is not bool:raise ValueError('Closed corners require boolean opt-in')
    horizontals, verticals = [], []
    for (x1, y1), (x2, y2) in segments:
        if abs(y2 - y1) < abs(x2 - x1):
            if abs(x2 - x1) >= min_side:
                horizontals.append((min(x1, x2), max(x1, x2), (y1 + y2) / 2.0))
        else:
            if abs(y2 - y1) >= min_side:
                verticals.append((min(y1, y2), max(y1, y2), (x1 + x2) / 2.0))

    found = []
    for i in range(len(verticals)):
        for j in range(i + 1, len(verticals)):
            a, b = verticals[i], verticals[j]
            left, right = sorted((a[2], b[2]))
            if right - left < min_side:
                continue
            top, bottom = max(a[0], b[0]), min(a[1], b[1])
            height = bottom - top
            if height < min_side:
                continue
            if not _covered(horizontals, top, left, right, join_tol, coverage):
                continue
            if not _covered(horizontals, bottom, left, right, join_tol, coverage):
                continue
            if closed_corners:
                # A page border and two partial IC sides can cover 80% of a
                # large hybrid rectangle. Require both inward horizontal ends
                # before deduplication hides the actual inner component frame.
                # The vertical spans already cover top..bottom by construction.
                span=min(8.,(right-left)/4)
                if any(not _covered(horizontals,y,lo,hi,join_tol,coverage)
                       for y in (top,bottom) for lo,hi in
                       ((left,left+span),(right-span,right))):continue
            box = [left, top, right, bottom]
            if deduplicate and any(_iou(box, other) > 0.5 for other in found):
                continue
            found.append(box)
    return sorted(found, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def _rectangle_red_score(red, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    height, width = red.shape
    sides = (
        red[max(0, y1 - 3):min(height, y1 + 4), max(0, x1 - 3):min(width, x2 + 4)],
        red[max(0, y2 - 3):min(height, y2 + 4), max(0, x1 - 3):min(width, x2 + 4)],
        red[max(0, y1 - 3):min(height, y2 + 4), max(0, x1 - 3):min(width, x1 + 4)],
        red[max(0, y1 - 3):min(height, y2 + 4), max(0, x2 - 3):min(width, x2 + 4)],
    )
    return sum(float(side.mean()) if side.size else 0.0 for side in sides) / 4.0


def _rectangle_red_coverage(red, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    height, width = red.shape
    sides = (
        (red[max(0, y1 - 3):min(height, y1 + 4), max(0, x1):min(width, x2 + 1)], 0),
        (red[max(0, y2 - 3):min(height, y2 + 4), max(0, x1):min(width, x2 + 1)], 0),
        (red[max(0, y1):min(height, y2 + 1), max(0, x1 - 3):min(width, x1 + 4)], 1),
        (red[max(0, y1):min(height, y2 + 1), max(0, x2 - 3):min(width, x2 + 4)], 1),
    )
    return min(float(side.any(axis=axis).mean()) if side.size else 0.0 for side, axis in sides)


def _covered(horizontals, y, left, right, join_tol, coverage):
    """Do collinear runs at ``y`` jointly cover at least ``coverage`` of the side?"""
    if right <= left:
        return False
    intervals = sorted((max(left, x1), min(right, x2)) for x1, x2, hy in horizontals
                       if abs(hy - y) <= join_tol and x2 > left and x1 < right)
    if not intervals:
        return False
    covered, reach = 0.0, left
    for x1, x2 in intervals:
        if x2 <= reach:
            continue
        covered += x2 - max(x1, reach)
        reach = max(reach, x2)
        if covered >= coverage * (right - left):
            return True
    return False


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1])
                       + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _is_page_frame(box, image_shape, designators):
    """Reject a sheet border mistaken for an IC only when it encloses other parts."""
    height, width = image_shape[:2]
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area < 0.35 * width * height:
        return False
    return sum(_inside(text["bbox"], box) for text in designators) >= 4


def classify_designator(text):
    """``'LED5'`` -> ``'led'``. ``None`` for power symbols and non-designators.

    Expects the **key**, i.e. the output of :func:`split_designator` -- not the raw
    OCR string. ``'-D1'`` and ``'U1 MP2236CGJ-Z'`` both reach here as ``'D1'`` /
    ``'U1'``; see that function for why the raw forms must not be used.

    Matching is **case-insensitive** (``'u1'`` -> ``box``, ``'c12'`` -> ``c``).
    Case is not information in this corpus: the official sheets write designators
    in upper case, so a lower-case reading is an OCR artefact of the same
    component, not a different one. The pattern stays anchored at both ends
    (``fullmatch``), which is what keeps values and power labels out --
    ``'100nF'``, ``'3.3V'``, ``'VCC'``, ``'GND'`` and ``'C12X9'`` all still fail.

    This answers the **vocabulary** question only: the returned type may still be
    unemittable (``'SW1'`` -> ``'switch'``), in which case ``__call__`` drops the
    designator rather than emitting it. Callers that need a component must test
    ``result in EMITTABLE_TYPES``.
    """
    value = str(text or "").strip()
    for prefix, type_code in DESIGNATOR_TYPES:
        if re.fullmatch(prefix + r"[0-9]+[A-Za-z]?", value, re.IGNORECASE):
            return type_code
    return None


def split_designator(raw):
    """OCR string -> ``(key, tail)``; ``(None, None)`` when it is not a designator.

    ``classify_designator`` needs the **key** alone, but RapidOCR does not always
    hand it over cleanly. Two failures are measured on the official ten cases, one
    instance each, and both cost a whole component even though everything else
    about that component was already correct:

    * **A leading separator survives OCR.** ``case7``/``case10``'s diode comes back
      as ``'-D1'`` (score 0.99 / 0.88), which ``^D[0-9]+$`` rejects. The diode's
      body cluster *is* found at gap 0, so the whole component is lost to one dash.
    * **The designator and the part number are read as one string.** ``case7``'s
      ``U1`` comes back as ``'U1 MP2236CGJ-Z'`` -- again rejected, while its
      rectangle *is* found at gap 0. The tail matters too: it is the only source of
      the ``Name`` field, and dropping it would leave ``U1`` right about the box and
      wrong about the text.

    Both repairs are pure string handling, and the regex is deliberately narrow:
    it only fires at the **start** of the string and requires ``letters`` then
    ``digits`` immediately. Measured over all ten cases that is **3 new hits, all
    three of them real GT keys, and zero false designators** -- ``100nF``,
    ``0.1μF``, ``3.3V``, ``ADJ(GND)``, ``1N4007`` and ``VCC`` all fail to match.
    """
    text = re.sub(r"^[^0-9A-Za-z]+", "", str(raw or "").strip())
    match = DESIGNATOR_SPLIT.match(text)
    if match is None:
        return None, None
    # A bare polarity suffix denotes a signal label, not a reference followed
    # by a component value. Preserve leading OCR separator recovery separately.
    if re.fullmatch(r'[+\-\u2212\u2013\u2014]+',match.group(2).strip()):
        return None,None
    return match.group(1).upper(), match.group(2).strip()


def split_joined_decimal_value(text):
    """Separate a horizontal OCR run containing a designator and decimal value."""
    raw = str(text.get("text") or "").strip()
    match = JOINED_DECIMAL_VALUE.fullmatch(raw)
    if match is None or classify_designator(match.group(1)) not in EMITTABLE_TYPES:
        return None
    x1, y1, x2, y2 = text["bbox"]
    if x2 - x1 <= 2 * (y2 - y1):
        return None
    key, tail = match.groups()
    boundary = x1 + (x2 - x1) * len(key) / len(raw)
    return ({**text, "text": key.upper(), "bbox": [x1, y1, boundary, y2]},
            {**text, "text": tail, "bbox": [boundary, y1, x2, y2]})


def is_known_part_label(raw, part_number_lookup):
    # The library also contains short designators and pin names such as U1 and OUT.
    return len(raw) >= 6 and raw.upper() in part_number_lookup


def _orient_from_wire(centre, split, radius=26):
    """Pin axis at ``centre``: the wire through the symbol runs one way only.

    The nominal footprint follows the axis (a capacitor is 16x20 with a vertical
    axis and 20x16 with a horizontal one), so this decides the footprint shape.
    """
    x, y = int(round(centre[0])), int(round(centre[1]))
    height, width = split["horizontal"].shape
    y1, y2 = max(0, y - radius), min(height, y + radius)
    x1, x2 = max(0, x - radius), min(width, x + radius)
    horizontal = int(split["horizontal"][y1:y2, x1:x2].sum())
    vertical = int(split["vertical"][y1:y2, x1:x2].sum())
    return ("v" if vertical >= horizontal else "h"), horizontal, vertical


class MorphDetector:
    """Detect components as ``nominal footprint centred on the pin axis``.

    Parameters mirror the ``detector`` block of ``configs/*.json``. Every pixel
    value below is calibrated against the official drawing scale (pin span 40 px,
    capacitor plate 48 px); re-measure before trusting them on another corpus.
    """

    #: Tells ``pipeline.run_case`` that this detector must be handed the OCR output
    #: up front, rather than having text bound onto it afterwards.
    consumes_text = True

    def __init__(self, settings=None, part_library=None):
        settings = dict(settings or {})
        self.ink_threshold = float(settings.get("ink_threshold", 60.0))
        self.text_pad = int(settings.get("text_pad", -4))
        self.min_wire_length = int(settings.get("min_wire_length", 60))
        self.max_wire_thickness = int(settings.get("max_wire_thickness", 8))
        self.blob_min_area = int(settings.get("blob_min_area", 8))
        self.cluster_max_gap = float(settings.get("cluster_max_gap", 8.0))
        self.anchor_max_gap = float(settings.get("anchor_max_gap", 45.0))
        self.rectangle_max_gap = float(settings.get("rectangle_max_gap", 120.0))
        self.rect_min_side = float(settings.get("rect_min_side", 40.0))
        self.closed_box_corners = settings.get('closed_box_corners',False)
        require(type(self.closed_box_corners) is bool,'Closed box corners require boolean opt-in')
        self.value_max_gap = float(settings.get("value_max_gap", 60.0))
        self.value_column_weight = float(settings.get("value_column_weight", 0.0))
        self.numeric_passive_values = bool(settings.get("numeric_passive_values", False))
        self.typed_resistor_values = bool(settings.get("typed_resistor_values", False))
        self.glyph_filter = bool(settings.get("glyph_filter", True))
        self.red_symbol_clusters = settings.get('red_symbol_clusters', False)
        require(type(self.red_symbol_clusters) is bool,
                'Red symbol clusters require boolean opt-in')
        self.retain_led_cluster_evidence = bool(settings.get("retain_led_cluster_evidence", False))
        self.body_extent_ratio = float(settings.get("body_extent_ratio", 0.75))
        require(0.0 < self.body_extent_ratio <= 1.0, "body_extent_ratio 必须落在 (0, 1]")
        self.anchor_min_offset = float(settings.get("anchor_min_offset", 6.0))
        self.power_symbols = bool(settings.get("power_symbols", False))
        self.net_ports = bool(settings.get("net_ports", False))
        self.exclusive_resistor_port_bodies = bool(settings.get("exclusive_resistor_port_bodies", False))
        self.port_ownership_review = None
        self.exclusive_power_texts = bool(settings.get("exclusive_power_texts", False))
        self.power_text_review = None
        self.ground_geometry = bool(settings.get("ground_geometry", False))
        self.resistor_geometry = bool(settings.get("resistor_geometry", False))
        self.small_owned_resistors = settings.get("small_owned_resistors", False)
        require(isinstance(self.small_owned_resistors, bool), "Small resistor recovery setting must be boolean")
        self.small_owned_resistor_review = None
        self.switch_geometry = bool(settings.get("switch_geometry", False))
        self.exclude_ic_pin_text = bool(settings.get("exclude_ic_pin_text", False))
        self.adaptive_footprint = bool(settings.get("adaptive_footprint", False))
        self.ic_pins = bool(settings.get("ic_pins", False))
        self.achromatic_ic_frames = settings.get('achromatic_ic_frames',False)
        require(type(self.achromatic_ic_frames) is bool,'Achromatic IC recovery requires boolean opt-in')
        self.achromatic_ic_review = None
        self.geometry_box_override = bool(settings.get("geometry_box_override", False))
        self.external_pin_number_guard = bool(settings.get("external_pin_number_guard", False))
        self.recover_capacitor_geometry = bool(settings.get("recover_capacitor_geometry", False))
        require(self.min_wire_length >= 3, "min_wire_length 至少为 3")
        require(self.max_wire_thickness >= 1, "max_wire_thickness 至少为 1")
        self.part_numbers = _load_part_numbers(part_library) if part_library else ()
        self.part_number_lookup = {name.upper(): name for name in self.part_numbers}
        if self.ic_pins:
            from .ic_pins import load_pin_library
            self.pin_library = load_pin_library(part_library)

    def __call__(self, rgb, texts=None):
        """Return detections in image (top-left origin) coordinates."""
        rgb = np.asarray(rgb)
        texts = list(texts or [])
        ink = ink_mask(rgb, self.ink_threshold)
        without_text = (ink & (1 - text_mask(ink.shape, texts, self.text_pad))).astype(np.uint8)

        split = split_wires(without_text, self.min_wire_length, self.max_wire_thickness)
        residual = (without_text & (1 - split["wire"])).astype(np.uint8)
        if self.red_symbol_clusters:
            # Coloured drawing convention: keep text/green wires out of the
            # passive-body inventory. Rectangle detection still uses the full
            # image; achromatic sheets retain the existing inventory.
            from .power import _red_mask
            symbol_ink = (_red_mask(rgb) & without_text).astype(np.uint8)
            if np.count_nonzero(symbol_ink) >= self.blob_min_area:
                symbol_split = split_wires(symbol_ink, self.min_wire_length,
                                           self.max_wire_thickness)
                residual = (symbol_ink & (1 - symbol_split['wire'])).astype(np.uint8)
        blobs, labels = blobs_of(residual, self.blob_min_area)
        if self.glyph_filter:
            boxes = [t["bbox"] for t in texts]
            blobs = [b for b in blobs if not any(_inside(b["bbox"], box) for box in boxes)]
        clusters = cluster_blobs(blobs, self.cluster_max_gap)
        rectangles = find_rectangles(split["segments"], self.rect_min_side,
                                     closed_corners=self.closed_box_corners)

        # 位号必须先过 `split_designator` —— 直接把 OCR 原文喂给
        # `classify_designator` 会让 `'-D1'` / `'U1 MP2236CGJ-Z'` 这种串整条丢掉，
        # 而它们的 body / 矩形其实都已经找对了（实测 3 个元件，见 `docs/验证记录.md`）。
        designators, value_texts = [], []
        for text in texts:
            raw = text["text"].strip()
            if is_known_part_label(raw, self.part_number_lookup):
                value_texts.append(text)
                continue
            inductor_value = re.fullmatch(r"(\d+(?:\.\d+)?[uµmM]?H)\s+L\d+", raw, re.IGNORECASE)
            if inductor_value:
                value_texts.append({**text, "text": inductor_value.group(1)})
                continue
            joined = split_joined_decimal_value(text)
            if joined:
                label_text, value_text = joined
                key, tail = label_text["text"], value_text["text"]
            else:
                label_text = value_text = text
                key, tail = split_designator(text["text"])
            type_code = classify_designator(key) if key is not None else None
            # A recognised designator whose type this detector cannot emit is
            # dropped *here*, before ``_assign`` can pair it with a symbol: an
            # unemittable designator that won a cluster would both starve a real
            # component (the assignment is one-to-one) and crash the
            # ``NOMINAL_FOOTPRINT[type_code]`` lookup below.
            if type_code in EMITTABLE_TYPES:
                designators.append({**label_text, "text": key})
                # 尾巴是 Name 的唯一来源：case7 的 `'U1 MP2236CGJ-Z'` 里，
                # `MP2236CGJ-Z` 既不在官方器件库里（`_snap` 会回落成原文），
                # 也不能从别处得到。丢掉它，U1 就会「框对、文本错」。
                if tail and (VALUE_LIKE.match(tail) or
                             self.typed_resistor_values and type_code == "r" and
                             is_resistance_value(tail)):
                    candidate = {**value_text, "text": tail}
                    if not VALUE_LIKE.match(tail):
                        candidate["resistor_only"] = True
                    value_texts.append(candidate)
            elif (VALUE_LIKE.match(text["text"].strip()) or
                  self.numeric_passive_values and
                  re.fullmatch(r"[1-9][0-9]{2}", text["text"].strip())):
                value_texts.append(text)
            elif self.typed_resistor_values and is_resistance_value(raw):
                value_texts.append({**text, "resistor_only": True})

        shaped, plain = [], []
        for text in designators:
            (shaped if classify_designator(text["text"]) == "box" else plain).append(text)

        detections = []
        used_rectangles = set()
        used_values = set()

        red = None
        if (shaped or self.geometry_box_override and plain) and rectangles:
            from .power import _red_mask
            red = _red_mask(rgb)
            red_rectangles = find_rectangles(
                split_wires(red.astype(np.uint8), int(self.rect_min_side),
                            self.max_wire_thickness)["segments"], self.rect_min_side,
                closed_corners=self.closed_box_corners)
            rectangles = red_rectangles + [
                box for box in rectangles
                if not any(_iou(box, red_box) > 0.5 for red_box in red_rectangles)]
            rectangles = [box for box in rectangles
                          if not _is_page_frame(box, rgb.shape, designators)]
        shaped_pairs = self._assign_rectangles(shaped, rectangles, used_rectangles, red)
        promoted = set()
        if self.geometry_box_override and red is not None:
            # Only the opt-in pass sees uncensored candidates; legacy IC assignments stay fixed.
            supplemental = find_rectangles(
                split_wires(red.astype(np.uint8), int(self.rect_min_side),
                            self.max_wire_thickness)["segments"], self.rect_min_side,
                deduplicate=False,closed_corners=self.closed_box_corners)
            known = {tuple(box) for box in rectangles}
            for box in supplemental:
                if tuple(box) not in known and not _is_page_frame(box, rgb.shape, designators):
                    rectangles.append(box)
                    known.add(tuple(box))
            overrides = self._assign_geometry_boxes(plain, rectangles, used_rectangles, red)
            promoted = {id(text) for text, _ in overrides}
            plain = [text for text in plain if id(text) not in promoted]
            shaped_pairs.extend(overrides)
        if self.exclude_ic_pin_text:
            ic_boxes = [rectangles[index] for _, index in shaped_pairs]
            plain = [text for text in plain
                     if not any(_inside(text["bbox"], box) for box in ic_boxes)]

        if self.external_pin_number_guard and shaped_pairs:
            from .pin_number_guard import external_pin_number_indices
            rejected = external_pin_number_indices(
                plain, rgb, [rectangles[index] for _, index in shaped_pairs])
            plain = [text for index, text in enumerate(plain) if index not in rejected]

        # Two-pin and power symbols: one-to-one against symbol clusters. A greedy
        # nearest-blob rule let the designator of one capacitor claim the plates of
        # its neighbour in a dense row, which costs a bbox failure *and* an FP.
        pairs = self._assign(plain, clusters)
        sheet_scale = sheet_symbol_scale(pairs) if self.adaptive_footprint else 1.0
        for text, cluster in pairs:
            type_code = classify_designator(text["text"])
            orientation = orient_from_anchor((cluster["cx"], cluster["cy"]),
                                             text["bbox"], split, self.anchor_min_offset)
            if type_code in BODY_AXIS_TYPES:
                orientation = body_axis(cluster["bbox"])
                cx, cy = body_box_centre(cluster["bbox"])
            else:
                cx, cy = body_centre(residual, labels, cluster, orientation,
                                     self.body_extent_ratio)
            size = NOMINAL_FOOTPRINT[type_code][orientation]
            footprint = [cx - size[0] / 2.0, cy - size[1] / 2.0,
                         cx + size[0] / 2.0, cy + size[1] / 2.0]
            output_footprint = None
            if self.adaptive_footprint and type_code in SCALED_FOOTPRINT:
                output_size = [dim * sheet_scale for dim in SCALED_FOOTPRINT[type_code][orientation]]
                output_footprint = [cx - output_size[0] / 2.0, cy - output_size[1] / 2.0,
                                    cx + output_size[0] / 2.0, cy + output_size[1] / 2.0]
            # Polarised devices: read the cathode bar off the ink (minus the
            # designator glyphs, which sit beside the symbol). ``0`` means the bar
            # was not found and the axis convention is kept.
            polarity = cathode_sign(without_text, (cx, cy), orientation) if \
                type_code in POLARISED_TYPES else None
            candidate = {
                "designator": text["text"].strip(), "type": type_code,
                "bbox": footprint, "centre": [cx, cy],
                "output_bbox": output_footprint,
                "orientation": orientation, "text_anchor": text,
                "pins": synthesize_passive_pins((cx, cy), orientation, type_code,
                                                cathode_sign=polarity or None),
                "score": float(text["score"]),
            }
            if type_code == 'l':
                # Preserve the origin of provisional axis-default pins. Later
                # image measurements may replace these only if still unchanged.
                candidate['nominal_coil_geometry'] = dict(
                    source='synthesized_passive_axis_defaults',bbox=list(footprint),
                    cluster_bbox=list(cluster['bbox']),orientation=orientation,
                    pins=[dict(number=p['number'],name=p['name'],point=list(p['point']))
                          for p in candidate['pins']])
            if type_code == "led" and self.retain_led_cluster_evidence:
                candidate["image_cluster"] = {"bbox": list(cluster["bbox"]), "members": int(cluster["members"])}
            if tile_binding_credible(candidate):
                detections.append(candidate)

        for text, index in shaped_pairs:
            box = rectangles[index]
            detections.append({
                "designator": text["text"].strip(), "type": "box",
                "bbox": [float(v) for v in box],
                "centre": [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
                "orientation": "box", "text_anchor": text,
                "pins": [],       # IC pin stubs are short; see module Limitations
                "score": float(text["score"]),
            })
            if id(text) in promoted:
                detections[-1]["geometry_box_override"] = True
            if self.closed_box_corners:
                detections[-1]['closed_frame_evidence']=dict(bbox=[float(v) for v in box])

        if self.resistor_geometry:
            from .resistor_geometry import find_resistor_bodies, recover_missing_resistors
            recover_missing_resistors(detections, plain, find_resistor_bodies(rgb))
        from .passive_recovery import recover_missing_passives
        recover_missing_passives(detections, plain, rgb)
        if self.recover_capacitor_geometry:
            from .capacitor_geometry import recover_missing_capacitors
            recover_missing_capacitors(detections, plain, rgb, sheet_scale=sheet_scale)
        self._bind_text_fields(detections, value_texts, used_values)
        for item in detections:
            if (item["type"] == "box" and item["name"] is None and
                    re.fullmatch(r"H[0-9]+[A-Za-z]?", item["designator"])):
                item["name"] = item["designator"]
        if self.resistor_geometry:
            from .resistor_geometry import assign_resistor_bodies, find_resistor_bodies
            for item, body in assign_resistor_bodies(detections, find_resistor_bodies(rgb)):
                cx, cy = (body[0] + body[2]) / 2, (body[1] + body[3]) / 2
                orientation = "h" if body[2] - body[0] > body[3] - body[1] else "v"
                width, height = NOMINAL_FOOTPRINT["r"][orientation]
                item["centre"] = [cx, cy]
                item["orientation"] = orientation
                item["bbox"] = [cx - width / 2, cy - height / 2,
                                cx + width / 2, cy + height / 2]
                item["output_bbox"] = body
                item["pins"] = synthesize_passive_pins(
                    (cx, cy), orientation, "r", offset=max(body[2] - body[0],
                                                              body[3] - body[1]))
        from .capacitor_geometry import assign_capacitor_plates, find_capacitor_plates
        for item, plate in assign_capacitor_plates(detections, find_capacitor_plates(rgb)):
            cx, cy = plate["centre"]
            plate_length = (plate["bbox"][2] - plate["bbox"][0]
                            if plate["orientation"] == "v" else
                            plate["bbox"][3] - plate["bbox"][1])
            offset = capacitor_plate_pin_offset(plate)
            if math.dist((cx, cy), item["centre"]) < 10:
                if plate_length >= 40 and item["orientation"] == plate["orientation"]:
                    item["pins"] = synthesize_passive_pins(item["centre"], item["orientation"],
                                                            "c", offset=offset)
                continue
            flipped = item["orientation"] != plate["orientation"]
            for key in ("bbox", "output_bbox"):
                box = item.get(key)
                if box is None:
                    continue
                width, height = box[2] - box[0], box[3] - box[1]
                if flipped:
                    width, height = height, width
                item[key] = [cx - width / 2, cy - height / 2,
                             cx + width / 2, cy + height / 2]
            item["centre"] = [cx, cy]
            item["orientation"] = plate["orientation"]
            item["pins"] = synthesize_passive_pins((cx, cy), plate["orientation"], "c",
                                                    offset=offset)
        if self.switch_geometry:
            from .switch_geometry import find_boxed_switches, find_rail_switches
            known = {item["designator"] for item in detections}
            boxed = [item for item in find_boxed_switches(rgb, texts)
                     if item["designator"] not in known]
            detections.extend(boxed)
            known.update(item["designator"] for item in boxed)
            detections.extend(find_rail_switches(rgb, texts, known))
        from .pin_geometry import recover_header_pins, recover_testpoints
        recover_header_pins(rgb, texts, detections)
        recover_testpoints(rgb, texts, detections)
        if self.ic_pins:
            from .ic_pins import detect_ic_pins
            from .power import _red_mask
            detect_ic_pins(detections, texts, self.pin_library, red=_red_mask(rgb))
        from .led_geometry import recover_parallel_leds, recover_vertical_leds
        recover_parallel_leds(rgb, texts, detections)
        recover_vertical_leds(rgb, texts, detections)
        if self.achromatic_ic_frames:
            from .achromatic_ic_frames import recover_achromatic_ics
            detections,self.achromatic_ic_review=recover_achromatic_ics(detections,texts,rgb)
        if self.net_ports:
            from .net_ports import detect_net_ports
            self.port_ownership_review = {} if self.exclusive_resistor_port_bodies else None
            ports = detect_net_ports(rgb, texts, detections,
                exclusive_resistor_bodies=self.exclusive_resistor_port_bodies,
                ownership_review=self.port_ownership_review)
            detections.extend(ports)
            port_texts = {id(item["text_anchor"]) for item in ports}
            texts = [text for text in texts if id(text) not in port_texts]
        if self.power_symbols:
            from .power import detect_power_symbols
            self.power_text_review = {} if self.exclusive_power_texts else None
            detections.extend(detect_power_symbols(rgb, texts, detections,
                exclusive_texts=self.exclusive_power_texts, text_review=self.power_text_review))
        if self.ground_geometry:
            from .ground_geometry import augment_ground_symbols
            augment_ground_symbols(rgb, detections)
        if self.small_owned_resistors:
            from .small_resistor_recovery import recover_small_owned_resistors
            existing_count = len(detections)
            detections, self.small_owned_resistor_review = recover_small_owned_resistors(detections, plain, rgb)
            self._bind_text_fields(detections[existing_count:], value_texts, used_values)
        return sorted(detections, key=lambda d: (d["bbox"][1], d["bbox"][0]))

    def _assign(self, texts, clusters):
        """One-to-one pairing of designators to symbol clusters, minimising total gap.

        A global assignment is what stops two designators from claiming the same
        symbol and leaving a third unanchored.
        """
        if not texts or not clusters:
            return []
        from scipy.optimize import linear_sum_assignment
        cost = np.full((len(texts), len(clusters)), 1e6)
        for r, text in enumerate(texts):
            for c, cluster in enumerate(clusters):
                gap = _gap(cluster["bbox"], text["bbox"])
                if gap <= self.anchor_max_gap:
                    cost[r, c] = gap + 0.05 * abs(cluster["cy"]
                                                 - (text["bbox"][1] + text["bbox"][3]) / 2.0)
        pairs = []
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] < 1e6:
                pairs.append((texts[r], clusters[c]))
        return pairs

    def _assign_geometry_boxes(self, texts, rectangles, used, red):
        from scipy.optimize import linear_sum_assignment
        from .visible_ic_pins import _horizontal_leads

        candidates = []
        for index, box in enumerate(rectangles):
            if index in used or any(_iou(box, rectangles[other]) > .2 for other in used):
                continue
            if _rectangle_red_coverage(red, box) < .85:
                continue
            swapped = [box[1], box[0], box[3], box[2]]
            leads = sum(len(_horizontal_leads(mask, bounds, side))
                        for mask, bounds in ((red, box), (red.T, swapped))
                        for side in ("left", "right"))
            if leads >= 3:
                candidates.append(index)
        if not texts or not candidates:
            return []
        cost = np.full((len(texts), len(candidates)), 1e6)
        for row, text in enumerate(texts):
            if text.get("score", 0) < .85:
                continue
            x1, y1, x2, y2 = text["bbox"]
            for column, index in enumerate(candidates):
                box = rectangles[index]
                outside = ((y2 <= box[1] + 2 and (y1 + y2) / 2 < box[1]) or
                           (y1 >= box[3] - 2 and (y1 + y2) / 2 > box[3]))
                if (box[0] <= (x1 + x2) / 2 <= box[2] and
                        outside and _gap(box, text["bbox"]) <= 40):
                    cost[row, column] = _gap(box, text["bbox"]) + .05 * abs(
                        (x1 + x2 - box[0] - box[2]) / 2)
            ordered = np.sort(cost[row])
            if len(ordered) > 1 and ordered[1] - ordered[0] < 2:
                cost[row] = 1e6
        result = []
        for row, column in zip(*linear_sum_assignment(cost)):
            if cost[row, column] < 1e6:
                index = candidates[column]
                used.add(index)
                result.append((texts[row], index))
        return result

    def _assign_rectangles(self, texts, rectangles, used, red=None):
        """Assign IC labels to nearby rectangles, favouring red component outlines."""
        if not texts or not rectangles:
            return []
        from scipy.optimize import linear_sum_assignment
        cost = np.full((len(texts), len(rectangles)), 1e6)
        red_scores = [_rectangle_red_score(red, rect) if red is not None else 0.0
                      for rect in rectangles]
        red_fractions = []
        for text in texts:
            fraction = 0.0
            if red is not None:
                x1, y1, x2, y2 = text["bbox"]
                patch = red[max(0, int(y1)):max(0, int(np.ceil(y2))),
                            max(0, int(x1)):max(0, int(np.ceil(x2)))]
                if patch.size:
                    fraction = float(np.mean(patch != 0))
            red_fractions.append(fraction)
        headers = set()
        for c, rect in enumerate(rectangles):
            for r, text in enumerate(texts):
                x1, y1, x2, y2 = text["bbox"]
                max_gap = 40.0 if re.fullmatch(r"H[0-9]+[A-Za-z]?", text["text"]) else self.rectangle_max_gap
                if (red is not None and red_fractions[r] < 0.05
                        and text.get("score", 0.0) >= 0.85
                        and rect[0] <= (x1 + x2) / 2 <= rect[2]
                        and (y2 <= rect[1] or y1 >= rect[3])
                        and _gap(rect, text["bbox"]) <= max_gap):
                    headers.add(c)
                    break
        for r, text in enumerate(texts):
            for c, rect in enumerate(rectangles):
                # A red side label is likely a pin number when a clear header exists.
                y1, y2 = text["bbox"][1], text["bbox"][3]
                if (c in headers and red_fractions[r] >= 0.12
                        and rect[1] < (y1 + y2) / 2 < rect[3]):
                    continue
                gap = _gap(rect, text["bbox"])
                max_gap = 40.0 if re.fullmatch(r"H[0-9]+[A-Za-z]?", text["text"]) else self.rectangle_max_gap
                if gap <= max_gap:
                    cost[r, c] = gap - 60.0 * red_scores[c]
        pairs = []
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] < 1e6:
                used.add(c)
                pairs.append((texts[r], c))
        return pairs

    def _bind_text_fields(self, detections, value_texts, used_values):
        """Assign the ``Name``/``value`` strings, one text per component.

        Nothing is invented: a component left without a candidate keeps ``None``,
        which is exactly what four of the official components hold. Emitting a
        neighbouring component's value instead would fail ``strict_text`` twice —
        once here and once at the neighbour.
        """
        targets = [d for d in detections if TEXT_FIELD.get(d["type"])]
        for detection in detections:
            # Both keys always exist, so a downstream reader never has to tell
            # "absent because this type has no such field" from "absent because
            # nothing was bound".
            detection["name"] = None
            detection["value"] = None
        if not targets or not value_texts:
            return
        from scipy.optimize import linear_sum_assignment
        cost = np.full((len(targets), len(value_texts)), 1e6)
        for r, detection in enumerate(targets):
            anchor = [min(detection["bbox"][0], detection["text_anchor"]["bbox"][0]),
                      min(detection["bbox"][1], detection["text_anchor"]["bbox"][1]),
                      max(detection["bbox"][2], detection["text_anchor"]["bbox"][2]),
                      max(detection["bbox"][3], detection["text_anchor"]["bbox"][3])]
            for c, text in enumerate(value_texts):
                if self.typed_resistor_values:
                    if text.get("resistor_only") and detection["type"] != "r":
                        continue
                    if detection["type"] == "r":
                        if not is_resistance_value(text["text"]):
                            continue
                        if (re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text["text"].strip()) and
                                not _numeric_resistor_owner(detection, text, detections)):
                            continue
                if detection.get("visible_passive_pins"):
                    from .passive_values import is_capacitance_value
                    if not is_capacitance_value(text["text"], allow_code=self.numeric_passive_values):
                        continue
                if detection.get("geometry_box_override"):
                    from .power import classify_power_label
                    a, b, c2, d = text["bbox"]
                    cx, cy = (a + c2) / 2, (b + d) / 2
                    inside_box = any(item["type"] == "box" and
                                     item["bbox"][0] <= cx <= item["bbox"][2] and
                                     item["bbox"][1] <= cy <= item["bbox"][3]
                                     for item in detections)
                    known_model = is_known_part_label(text["text"].strip(), self.part_number_lookup)
                    if not known_model and (inside_box or classify_power_label(text["text"]) is not None):
                        continue
                if (self.numeric_passive_values and
                        re.fullmatch(r"[1-9][0-9]{2}", text["text"].strip()) and
                        detection["type"] not in {"r", "c", "l"}):
                    continue
                gap = _gap(anchor, text["bbox"])
                if gap <= self.value_max_gap:
                    known_name = (TEXT_FIELD[detection["type"]] == "name" and
                                  text["text"].strip().upper() in self.part_number_lookup)
                    if known_name:
                        cost[r, c] = gap - self.value_max_gap
                    else:
                        label = detection["text_anchor"]["bbox"]
                        label_x = (label[0] + label[2]) / 2.0
                        value_x = (text["bbox"][0] + text["bbox"][2]) / 2.0
                        cost[r, c] = gap + self.value_column_weight * abs(label_x - value_x)
        for r, c in zip(*linear_sum_assignment(cost)):
            if cost[r, c] >= 1e6:
                continue
            detection, text = targets[r], value_texts[c]
            field = TEXT_FIELD[detection["type"]]
            if field == "name":
                snapped = self._snap(text)
                detection["name"] = snapped if snapped is not None else text["text"].strip()
                if self.closed_box_corners and detection['type']=='box':
                    detection['model_text_anchor']=dict(text,bbox=list(text['bbox']))
            else:
                detection["value"] = text["text"]
            used_values.add(c)

    def _snap(self, text):
        """Repair an OCR part number against the official library, or reject it.

        ``strict_text`` means a wrong ``Name`` is worth nothing, so an
        unrecognised string is dropped rather than emitted. 12 of the 14 distinct
        part numbers in the official ten cases are in the library.
        """
        if not self.part_numbers:
            return text["text"].strip()
        return self.part_number_lookup.get(text["text"].strip().upper())


def _load_part_numbers(path):
    import json
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    require(isinstance(data, dict) and data, "器件库必须是非空 object")
    return tuple(sorted(data))
