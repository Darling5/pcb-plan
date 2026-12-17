"""Morph symbol-segmenter regressions. Synthetic ink only: no model, no real cases.

Every assertion here pins a *measured* decision recorded in ``segment.py``'s
docstrings, so a later "simplification" that quietly reverses one of them fails
loudly instead of silently costing accuracy on the official sheets.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb_plan1.segment import (  # noqa: E402
    BODY_AXIS_TYPES, DESIGNATOR_TYPES, EMITTABLE_TYPES, FOOTPRINT_BLOCKED_TYPES,
    NOMINAL_FOOTPRINT, PASSIVE_PIN_OFFSET, MorphDetector,
    _gap, _inside, _is_page_frame, _load_part_numbers, background_colour, blobs_of, body_axis,
    body_box_centre, body_centre, capacitor_plate_pin_offset, classify_designator,
    cluster_blobs, find_rectangles,
    ink_mask, is_known_part_label, orient_from_anchor, passive_pin_points, sheet_symbol_scale,
    split_designator, split_wires,
    synthesize_passive_pins, text_mask, tile_binding_credible, _rectangle_red_score,
)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 30, 30)


def sheet(height=240, width=240, colour=WHITE):
    return np.full((height, width, 3), colour, dtype=np.uint8)


def paint(image, x1, y1, x2, y2, colour=BLACK):
    """Half-open box, matching ``bbox`` semantics elsewhere in the project."""
    image[y1:y2, x1:x2] = colour
    return image


def text_of(value, bbox, score=0.99):
    return {"text": value, "bbox": [float(v) for v in bbox], "score": score}


def capacitor_sheet(height=240, width=240, centre=60):
    """A vertical capacitor whose body spans rows 100-115, so its centre is 107.5.

    Pin stubs are 20 px, matching the official sheets, and therefore *shorter*
    than ``min_wire_length``: the wire stage leaves them in the residual, which is
    exactly the accident that biases a plain centroid. Pixel columns are
    half-open, so a body drawn from ``centre - 24`` to ``centre + 24`` has its
    centroid at ``centre - 0.5``.
    """
    image = sheet(height, width)
    paint(image, centre - 24, 100, centre + 24, 104)     # top plate, 48 px wide
    paint(image, centre - 24, 112, centre + 24, 116)     # bottom plate
    paint(image, centre - 2, 80, centre + 2, 100)        # pin stub above
    paint(image, centre - 2, 116, centre + 2, 136)       # pin stub below
    return image


def biased_capacitor():
    """A capacitor with a 50 px stub on one side only.

    50 px, not 60: a stub at ``min_wire_length`` is consumed by the wire stage
    instead of staying in the residual, which is the whole mechanism. The
    asymmetry is what biases a plain centroid -- symmetric stubs do not.
    """
    image = sheet(240, 240)
    paint(image, 36, 100, 84, 104)
    paint(image, 36, 112, 84, 116)
    paint(image, 58, 50, 62, 100)
    return image


def inductor_sheet(height=240, width=240, centre=60):
    """A horizontal inductor whose coil runs *along* the pin axis, at ``(60, 60)``.

    The coil is 34 px wide and 10 px tall: thicker than ``max_wire_thickness`` (8)
    and shorter than ``min_wire_length`` (60), so it stays in the residual. The
    stubs run out to both pin tips, so the cluster box centre *is* the symbol
    centre -- which is the whole reason :func:`body_box_centre` is used for ``l``
    instead of :func:`body_centre`.
    """
    image = sheet(height, width)
    paint(image, centre - 17, centre - 5, centre + 17, centre + 5)     # coil, 34x10
    paint(image, centre - 37, centre - 2, centre - 17, centre + 2)     # left stub
    paint(image, centre + 17, centre - 2, centre + 37, centre + 2)     # right stub
    return image


class MaskTests(unittest.TestCase):
    def test_background_is_the_modal_colour_not_the_mean(self):
        image = sheet(40, 40)
        paint(image, 0, 0, 40, 4, BLACK)     # 10% black ink
        self.assertEqual(list(background_colour(image)), [255, 255, 255])

    def test_ink_mask_is_background_relative_so_a_red_symbol_counts(self):
        image = sheet(20, 20)
        paint(image, 5, 5, 15, 15, RED)
        mask = ink_mask(image, 60.0)
        self.assertEqual(int(mask[10, 10]), 1)
        self.assertEqual(int(mask[0, 0]), 0)

    def test_text_mask_shrinks_on_negative_pad_and_grows_on_positive(self):
        texts = [text_of("C1", [10, 10, 30, 30])]
        self.assertEqual(int(text_mask((40, 40), texts, pad=-2).sum()), 16 * 16)
        self.assertEqual(int(text_mask((40, 40), texts, pad=+2).sum()), 24 * 24)
        self.assertEqual(int(text_mask((40, 40), texts, pad=0).sum()), 20 * 20)

    def test_text_mask_clips_at_the_image_edge(self):
        texts = [text_of("C1", [-20, -20, 10, 10])]
        self.assertEqual(int(text_mask((40, 40), texts, pad=0).sum()), 10 * 10)


class GeometryTests(unittest.TestCase):
    def test_gap_is_zero_when_boxes_overlap(self):
        self.assertEqual(_gap([0, 0, 10, 10], [5, 5, 15, 15]), 0.0)
        self.assertEqual(_gap([0, 0, 10, 10], [14, 0, 20, 10]), 4.0)

    def test_inside_allows_a_small_overshoot(self):
        self.assertTrue(_inside([11, 11, 29, 29], [10, 10, 30, 30], slack=2.0))
        self.assertFalse(_inside([0, 11, 29, 29], [10, 10, 30, 30], slack=2.0))

    def test_cluster_blobs_is_transitive(self):
        blobs = [{"label": i, "cx": 5 + 14 * i, "cy": 5, "area": 100,
                  "bbox": [0 + 14 * i, 0, 10 + 14 * i, 10]} for i in range(3)]
        # A-B and B-C are within 8 px, A-C is not; union-find must still join all.
        self.assertEqual(len(cluster_blobs(blobs, max_gap=8.0)), 1)
        self.assertEqual(len(cluster_blobs(blobs, max_gap=3.0)), 3)

    def test_blobs_of_returns_labels_that_index_into_the_label_image(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        paint(mask, 2, 2, 12, 12, 1)
        paint(mask, 25, 25, 35, 35, 1)
        blobs, labels = blobs_of(mask, min_area=8)
        self.assertEqual(len(blobs), 2)
        for blob in blobs:
            self.assertEqual(int(labels[int(blob["cy"]), int(blob["cx"])]), blob["label"])

    def test_blobs_of_drops_specks(self):
        mask = np.zeros((40, 40), dtype=np.uint8)
        paint(mask, 2, 2, 12, 12, 1)
        paint(mask, 30, 30, 32, 32, 1)       # 4 px, below min_area
        blobs, _ = blobs_of(mask, min_area=8)
        self.assertEqual(len(blobs), 1)


class SplitWiresTests(unittest.TestCase):
    def test_a_plate_shorter_than_min_length_stays_in_the_residual(self):
        mask = np.zeros((120, 120), dtype=np.uint8)
        paint(mask, 10, 50, 58, 54, 1)       # 48 px: a capacitor plate
        split = split_wires(mask, min_length=60, max_thickness=8)
        self.assertEqual(split["counts"]["horizontal"], 0)

    def test_a_long_thin_run_is_a_wire(self):
        mask = np.zeros((120, 120), dtype=np.uint8)
        paint(mask, 10, 50, 110, 54, 1)      # 100 px, 4 px thick
        split = split_wires(mask, min_length=60, max_thickness=8)
        self.assertEqual(split["counts"]["horizontal"], 1)
        self.assertEqual(int(split["wire"][52, 60]), 1)

    def test_a_thick_run_is_not_a_wire_however_long(self):
        mask = np.zeros((120, 120), dtype=np.uint8)
        paint(mask, 10, 40, 110, 70, 1)      # 100 px long but 30 px thick
        split = split_wires(mask, min_length=60, max_thickness=8)
        self.assertEqual(split["counts"]["horizontal"], 0)


class RectangleTests(unittest.TestCase):
    @staticmethod
    def box_segments(left=100, right=220, top=50, bottom=150, top_span=None):
        span = (left, right) if top_span is None else top_span
        return [
            ((left, top), (left, bottom)),
            ((right, top), (right, bottom)),
            ((span[0], top), (span[1], top)),
            ((left, bottom), (right, bottom)),
        ]

    def test_a_clean_box_is_found(self):
        found = find_rectangles(self.box_segments(), min_side=40.0)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0], [100.0, 50.0, 220.0, 150.0])

    def test_corner_support_rejects_hybrid_before_it_deduplicates_true_frame(self):
        segments=[((80,10),(80,190)),*self.box_segments()]
        self.assertEqual(find_rectangles(segments),[[80.,50.,220.,150.]])
        self.assertEqual(find_rectangles(segments,closed_corners=True),[[100.,50.,220.,150.]])

    def test_corner_support_allows_missing_middle_of_side(self):
        segments=self.box_segments()[:2]+[
            ((100,50),(145,50)),((165,50),(220,50)),((100,150),(220,150))]
        self.assertEqual(find_rectangles(segments,closed_corners=True),[[100.,50.,220.,150.]])

    def test_a_clipped_top_edge_is_tolerated_at_coverage_0_8(self):
        segments = self.box_segments(top_span=(100, 202))   # 102/120 = 0.85 of the side
        self.assertEqual(len(find_rectangles(segments, min_side=40.0, coverage=0.8)), 1)
        self.assertEqual(len(find_rectangles(segments, min_side=40.0, coverage=1.0)), 0)

    def test_a_top_edge_split_into_collinear_runs_is_joined(self):
        segments = self.box_segments()[:2] + [
            ((100, 50), (150, 50)), ((152, 50), (220, 50)),   # 2 px gap
            ((100, 150), (220, 150)),
        ]
        self.assertEqual(len(find_rectangles(segments, min_side=40.0, join_tol=6.0)), 1)

    def test_the_rectangle_is_the_overlap_of_the_two_verticals(self):
        # The right edge runs on into a pin wire, so the two verticals do not
        # share endpoints; an exact-endpoint test would reject this box.
        segments = [
            ((100, 50), (100, 150)),
            ((220, 50), (220, 260)),
            ((100, 50), (220, 50)),
            ((100, 150), (220, 150)),
        ]
        found = find_rectangles(segments, min_side=40.0)
        self.assertEqual(found, [[100.0, 50.0, 220.0, 150.0]])

    def test_a_side_shorter_than_min_side_is_not_a_rectangle(self):
        segments = self.box_segments(right=110)          # only 10 px wide
        self.assertEqual(find_rectangles(segments, min_side=40.0), [])

    def test_sheet_frame_cannot_claim_an_ic_label_and_hide_other_parts(self):
        frame = [20, 20, 980, 780]
        labels = [text_of(f"R{i}", [100 + 100 * i, 150, 125 + 100 * i, 170])
                  for i in range(4)]
        self.assertTrue(_is_page_frame(frame, (800, 1000), labels))
        self.assertFalse(_is_page_frame(frame, (800, 1000), labels[:1]))
        self.assertFalse(_is_page_frame([100, 100, 400, 500], (800, 1000), labels))


class BodyCentreTests(unittest.TestCase):
    def test_centre_is_the_body_midpoint_not_the_area_centroid(self):
        residual = ink_mask(biased_capacitor(), 60.0)
        blobs, labels = blobs_of(residual, min_area=8)
        cluster = cluster_blobs(blobs, max_gap=8.0)[0]
        cx, cy = body_centre(residual, labels, cluster, "v", 0.75)
        self.assertAlmostEqual(cx, 59.5, places=6)
        self.assertAlmostEqual(cy, 107.5, places=6)
        # The one-sided stub is what the plain area centroid gets wrong.
        self.assertLess(cluster["cy"], cy - 5.0)

    def test_symmetric_stubs_leave_the_centroid_unbiased(self):
        residual = ink_mask(capacitor_sheet(), 60.0)
        blobs, labels = blobs_of(residual, min_area=8)
        cluster = cluster_blobs(blobs, max_gap=8.0)[0]
        self.assertAlmostEqual(cluster["cy"], 107.5, places=6)
        self.assertAlmostEqual(body_centre(residual, labels, cluster, "v")[1], 107.5, places=6)


class DesignatorTests(unittest.TestCase):
    def test_longest_prefix_wins_so_led_is_not_an_inductor(self):
        self.assertEqual(classify_designator("LED5"), "led")
        self.assertEqual(classify_designator("L1"), "l")
        self.assertEqual(classify_designator("LED10A"), "led")

    def test_prefix_to_official_type(self):
        for text, expected in (("C151", "c"), ("R164", "r"), ("U1", "box"),
                               ("D1", "d"), ("C7B", "c")):
            self.assertEqual(classify_designator(text), expected)

    def test_non_designators_are_rejected(self):
        for text in ("GND", "3.3V", "\u2205109", "C", "C12X9", "", None, "100nF"):
            self.assertIsNone(classify_designator(text), msg=repr(text))

    def test_case_is_folded_so_an_ocr_lowercase_reading_still_resolves(self):
        """OCR is not reliable about case; the same part reads ``U1`` or ``u1``.

        Measured on the 300-case corpus, the unmapped designators include
        ``'u1'``/``'u2'`` (Box) and ``'c12'``/``'c13'`` (C) purely because of case.
        Folding it cannot merge two real designators: the official sheets never
        write two that differ only in case.
        """
        for text, expected in (("u1", "box"), ("U1", "box"), ("c12", "c"),
                               ("C12", "c"), ("r5", "r"), ("d2", "d"),
                               ("l3", "l"), ("led4", "led"), ("Led4", "led")):
            with self.subTest(text=text):
                self.assertEqual(classify_designator(text), expected)
        # Multi-letter family prefixes must fold too -- the real corpus writes the
        # capacitor ``CvC``/``Cf`` and the IC ``xSC``/``oo``, which would miss a
        # case-sensitive table. ``rref``/``rsense`` also pin longest-prefix-first
        # against the shorter ``R``/``RS`` rows.
        for text, expected in (("CvC1", "c"), ("cvc1", "c"), ("Cf1", "c"),
                               ("rref1", "r"), ("Rsense2", "r"), ("xSC3", "box"),
                               ("oo14", "box"), ("IntVcc1", "box")):
            with self.subTest(text=text):
                self.assertEqual(classify_designator(text), expected)

    def test_ic_and_usb_are_box_because_box_never_looks_up_a_footprint(self):
        """``IC``/``USB`` are the added prefixes; both must route to the rectangle path.

        A ``box`` designator is assigned to a detected rectangle and never reaches
        ``NOMINAL_FOOTPRINT[type_code]``, so these two carry no crash risk. A bare
        ``IC``/``USB`` with no number is not a designator.
        """
        for text in ("IC2", "ic2", "USB1", "usb3", "USB10"):
            with self.subTest(text=text):
                self.assertEqual(classify_designator(text), "box")
        for text in ("IC", "USB", "ic", "usb"):
            with self.subTest(text=text):
                self.assertIsNone(classify_designator(text))

    def test_vocabulary_only_prefixes_are_recognised_but_not_emittable(self):
        """The decidable-but-unemittable prefixes (``DESIGNATOR_TYPES`` docstring).

        Measured over the 300 proxy cases: ``SW`` 51/51 and ``S`` 17/17 land on
        ``Switch`` and on nothing else, ``TP`` 53/53 on ``PIN``, ``QP`` 1/1 on
        ``MOSFET``. They sit in the vocabulary so the classifier can name them, and
        outside ``EMITTABLE_TYPES`` so ``__call__`` drops the designator.
        """
        for text, expected in (("SW1", "switch"), ("sw2", "switch"), ("S14", "switch"),
                               ("s3", "switch"), ("TP1", "pin"), ("tp18", "pin"),
                               ("QP1", "mosfet")):
            with self.subTest(text=text):
                self.assertEqual(classify_designator(text), expected)
                self.assertNotIn(expected, EMITTABLE_TYPES)

    def test_q_alone_stays_unmapped_because_it_is_a_perfect_coin_flip(self):
        """``Q`` is BJT 33 / MOSFET 33 in the proxy, and both are 3-pin.

        Neither the prefix nor the pin count separates the two, so a mapping would
        be a coin flip that also removes the component from the value pool.
        """
        for text in ("Q1", "Q2", "Q15"):
            with self.subTest(text=text):
                self.assertIsNone(classify_designator(text))

    def test_the_short_s_prefix_requires_digits_right_after_it(self):
        """``S`` must not swallow a sheet name or a word that merely starts with S."""
        for text in ("Schematic1", "SCHEMATIC1", "SEG1", "SW", "TP"):
            with self.subTest(text=text):
                self.assertIsNone(classify_designator(text))

    def test_every_emittable_type_has_a_footprint_or_is_box(self):
        """The invariant that keeps ``MorphDetector.__call__`` from raising.

        ``__call__`` does ``NOMINAL_FOOTPRINT[type_code]`` for every designator
        whose type is emittable and is *not* ``box``. So every emittable type must
        either be ``box`` or have a measured footprint.
        """
        for type_code in EMITTABLE_TYPES:
            with self.subTest(type_code=type_code):
                self.assertTrue(type_code == "box" or type_code in NOMINAL_FOOTPRINT,
                                msg=f"{type_code!r} 既不是 box 也没有 footprint")

    def test_the_vocabulary_only_types_are_the_documented_footprint_blocked_ones(self):
        """The two-table split, and why it is what makes completion safe.

        A type the vocabulary can name is either emittable or explicitly recorded
        as footprint-blocked. Without this invariant, adding a prefix for a type
        with no footprint would let a designator reach
        ``NOMINAL_FOOTPRINT[type_code]`` and crash the whole run -- and ``m/M`` is
        a multiplier in the final score, so a crash is far worse than an FN.
        """
        nameable = {type_code for _prefix, type_code in DESIGNATOR_TYPES}
        self.assertTrue(nameable <= EMITTABLE_TYPES | FOOTPRINT_BLOCKED_TYPES,
                        msg=f"未标注的类型：{nameable - EMITTABLE_TYPES - FOOTPRINT_BLOCKED_TYPES}")
        # The blocked set is exactly the vocabulary-only group: nothing emittable hides there.
        self.assertFalse(EMITTABLE_TYPES & FOOTPRINT_BLOCKED_TYPES)
        self.assertTrue({"switch", "pin", "mosfet"} <= nameable)

    def test_no_prefix_shadows_another(self):
        """Longest-prefix-first: every prefix's own key must classify as its own type."""
        for prefix, type_code in DESIGNATOR_TYPES:
            sample = prefix + "1"
            with self.subTest(prefix=prefix):
                self.assertEqual(classify_designator(sample), type_code)


class SplitDesignatorTests(unittest.TestCase):
    """``split_designator`` feeds ``classify_designator``, so it is the gate that
    decides whether a whole component exists.

    Two OCR habits cost a component each on the official ten cases -- a surviving
    leading separator (``'-D1'``) and a designator merged with its part number
    (``'U1 MP2236CGJ-Z'``).  Both times the *geometry* was already right and only
    the string was wrong, which is why the repair is string-only.  The regex is
    deliberately narrow: over the ten cases it fires on **3** new strings and all
    three are real GT keys.
    """

    def test_a_clean_designator_passes_through_with_an_empty_tail(self):
        for text in ("C151", "R164", "U1", "D1", "LED5", "C7B"):
            with self.subTest(text=text):
                self.assertEqual(split_designator(text), (text, ""))

    def test_polarity_signal_names_do_not_create_components(self):
        for text in ('C1+','C8+','C1-','C16−','C4 +','R12 –'):
            with self.subTest(text=text):self.assertEqual(split_designator(text),(None,None))
        self.assertEqual(split_designator('C1 100nF'),('C1','100nF'))
        self.assertEqual(split_designator('-D1'),('D1',''))
        self.assertEqual(split_designator('U1 MP2236CGJ-Z'),('U1','MP2236CGJ-Z'))

    def test_a_leading_separator_is_stripped(self):
        """``'-D1'`` is what case7/case10's diode actually comes back as."""
        self.assertEqual(split_designator("-D1"), ("D1", ""))
        self.assertEqual(split_designator("\u2022R2"), ("R2", ""))
        self.assertEqual(split_designator("--C3"), ("C3", ""))

    def test_a_merged_designator_and_part_number_keeps_the_tail(self):
        """The tail is the only source of ``Name`` -- dropping it is not neutral."""
        self.assertEqual(split_designator("U1 MP2236CGJ-Z"), ("U1", "MP2236CGJ-Z"))
        self.assertEqual(split_designator("U1\tMP2236CGJ-Z"), ("U1", "MP2236CGJ-Z"))
        self.assertEqual(split_designator("c3"), ("C3", ""))

    def test_the_tail_is_not_stripped_of_its_own_separators(self):
        """``MP2236CGJ-Z`` ends in a hyphen-letter; only the *leading* run goes."""
        self.assertEqual(split_designator("U1 MP2236CGJ-Z")[1], "MP2236CGJ-Z")
        self.assertEqual(split_designator("U3 AMS1117-3.3")[1], "AMS1117-3.3")

    def test_values_and_power_labels_are_not_designators(self):
        """The measured safety property.  Each of these must yield no key.

        ``100nF``/``0.1uF``/``3.3V``/``1N4007`` start with a digit; ``ADJ(GND)``
        and ``VCC`` have no digit right after their letters.
        """
        for text in ("100nF", "0.1\u03bcF", "3.3V", "ADJ(GND)", "1N4007", "VCC",
                     "VOUT(TAB)", "1uF", "10uH", "22nF", "\u2205109", "GND", ""):
            with self.subTest(text=text):
                self.assertEqual(split_designator(text), (None, None))

    def test_none_is_not_a_designator(self):
        self.assertEqual(split_designator(None), (None, None))

    def test_the_split_agrees_with_classify_designator_on_every_real_key(self):
        """The two functions are used together; they must not disagree."""
        for text in ("C151", "R164", "U1", "D1", "LED5", "C7B", "-D1",
                     "U1 MP2236CGJ-Z"):
            with self.subTest(text=text):
                key, _tail = split_designator(text)
                self.assertIsNotNone(classify_designator(key))

    def test_whitespace_alone_is_not_a_designator(self):
        self.assertEqual(split_designator("   "), (None, None))
        self.assertEqual(split_designator("---"), (None, None))


class FootprintTests(unittest.TestCase):
    def test_vertical_and_horizontal_footprints_are_transposes(self):
        for type_code, shapes in NOMINAL_FOOTPRINT.items():
            self.assertEqual(shapes["v"][0], shapes["h"][1], msg=type_code)
            self.assertEqual(shapes["v"][1], shapes["h"][0], msg=type_code)

    def test_the_thinnest_vertical_footprint_still_beats_a_wire_stroke(self):
        # A pin stub is ~4 px wide, so the body must be measurable against it.
        self.assertGreaterEqual(NOMINAL_FOOTPRINT["l"]["v"][0], 6.0)


class PassivePinTests(unittest.TestCase):
    def test_pins_span_forty_pixels_about_the_centre(self):
        for type_code in ("c", "r", "l", "d", "led"):
            for axis in ("v", "h"):
                first, second = passive_pin_points((100.0, 50.0), axis, type_code)
                self.assertAlmostEqual(
                    ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5,
                    2 * PASSIVE_PIN_OFFSET, places=6)
                self.assertAlmostEqual((first[0] + second[0]) / 2, 100.0, places=6)
                self.assertAlmostEqual((first[1] + second[1]) / 2, 50.0, places=6)

    def test_pin_one_is_the_lower_end_of_a_vertical_axis(self):
        first, second = passive_pin_points((100.0, 50.0), "v", "c")
        self.assertGreater(first[1], second[1])          # image y grows downward

    def test_pin_one_is_the_left_end_horizontally_except_for_leds(self):
        for type_code in ("c", "r", "l", "d"):
            first, _ = passive_pin_points((100.0, 50.0), "h", type_code)
            self.assertLess(first[0], 100.0, msg=type_code)
        first, _ = passive_pin_points((100.0, 50.0), "h", "led")
        self.assertGreater(first[0], 100.0)              # the LED is drawn mirrored

    def test_pin_names(self):
        numbers = synthesize_passive_pins((0.0, 0.0), "v", "c")
        self.assertEqual([p["name"] for p in numbers], ["1", "2"])
        diodes = synthesize_passive_pins((0.0, 0.0), "v", "led")
        self.assertEqual([p["name"] for p in diodes], ["K", "A"])
        self.assertEqual([p["number"] for p in diodes], ["1", "2"])

    def test_an_unknown_type_contributes_no_pins_rather_than_wrong_ones(self):
        self.assertEqual(synthesize_passive_pins((0.0, 0.0), "v", "gnd"), [])
        self.assertEqual(synthesize_passive_pins((0.0, 0.0), "v", "box"), [])


class OrientationTests(unittest.TestCase):
    def test_the_designator_offset_points_across_the_axis(self):
        # A label set to the right of the symbol: the axis is vertical.
        self.assertEqual(orient_from_anchor((60.0, 107.5), [90, 90, 140, 125]), "v")
        # A label set above the symbol: the axis is horizontal.
        self.assertEqual(orient_from_anchor((60.0, 107.5), [20, 20, 100, 50]), "h")

    def test_a_centred_designator_falls_back_to_the_wire(self):
        split = {"horizontal": np.zeros((120, 120), dtype=np.uint8),
                 "vertical": np.zeros((120, 120), dtype=np.uint8)}
        split["horizontal"][55:65, 55:65] = 1
        self.assertEqual(orient_from_anchor((60.0, 60.0), [59, 59, 61, 61], split), "h")

    def test_a_centred_designator_without_a_wire_defaults_to_vertical(self):
        self.assertEqual(orient_from_anchor((60.0, 60.0), [59, 59, 61, 61]), "v")


class BodyAxisTests(unittest.TestCase):
    def test_large_capacitor_pin_offset_follows_visible_plate(self):
        small = {"orientation": "h", "bbox": [10, 10, 20, 43]}
        large = {"orientation": "h", "bbox": [10, 10, 20, 54.5]}
        self.assertEqual(capacitor_plate_pin_offset(small), PASSIVE_PIN_OFFSET)
        self.assertAlmostEqual(capacitor_plate_pin_offset(large), 53.4)

    def test_sheet_scale_uses_plate_length_and_ignores_wire_outliers(self):
        pairs = [
            (text_of("C1", [0, 0, 1, 1]), {"bbox": [0, 0, 50, 15]}),
            (text_of("C2", [0, 0, 1, 1]), {"bbox": [0, 0, 40, 110]}),
            (text_of("C3", [0, 0, 1, 1]), {"bbox": [0, 0, 50, 16]}),
            (text_of("R1", [0, 0, 1, 1]), {"bbox": [0, 0, 400, 400]}),
        ]
        self.assertAlmostEqual(sheet_symbol_scale(pairs), 50 / 34)

    def test_only_the_inductor_reads_its_axis_off_the_body(self):
        # The rule assumes the body runs *along* the pin axis. That holds for the
        # coil of an inductor and fails for a capacitor, whose plates run *across*
        # the axis -- so the capacitor must stay on the designator offset. Adding a
        # type here without re-measuring its elongation flips its footprint.
        self.assertEqual(BODY_AXIS_TYPES, ("l",))
        self.assertNotIn("c", BODY_AXIS_TYPES)

    def test_body_axis_follows_elongation_and_breaks_the_tie_horizontal(self):
        self.assertEqual(body_axis([0.0, 0.0, 74.0, 10.0]), "h")   # wider than tall
        self.assertEqual(body_axis([0.0, 0.0, 10.0, 74.0]), "v")   # taller than wide
        self.assertEqual(body_axis([0.0, 0.0, 10.0, 10.0]), "h")   # `>=` breaks ties

    def test_body_box_centre_is_the_ink_box_midpoint(self):
        # The inductor's ink runs out to both pin tips, so the box midpoint is the
        # symbol centre; body_centre would land on the coil's arc pattern instead.
        self.assertEqual(body_box_centre([23.0, 55.0, 97.0, 65.0]), (60.0, 60.0))


class DetectorTests(unittest.TestCase):
    def test_confirmed_tight_glyph_box_avoids_tile_padding_overlap(self):
        anchor={'text':'C7','score':.98,'source':'tile','bbox':[20,20,52,44],
                'measured_reference_confirmation':{'text':'C7','bbox':[25,24,42,34],
                    'readings':[{'text':'C7','score':.99},{'text':'C7','score':.98}]}}
        item={'bbox':[38,36,58,52],'text_anchor':anchor}
        self.assertTrue(tile_binding_credible(item))
        # Weak or contradictory confirmation cannot replace the original box.
        anchor['measured_reference_confirmation']['readings'][1]['score']=.7
        self.assertFalse(tile_binding_credible(item))
        anchor['measured_reference_confirmation']['readings'][1]={'text':'C8','score':.99}
        self.assertFalse(tile_binding_credible(item))

    def test_confirmed_glyph_box_still_rejects_body_on_actual_text(self):
        anchor={'text':'R8','score':.98,'source':'tile','bbox':[20,20,52,44],
                'measured_reference_confirmation':{'text':'R8','bbox':[25,24,42,34],
                    'readings':[{'text':'R8','score':.99},{'text':'R8','score':.98}]}}
        self.assertFalse(tile_binding_credible({'bbox':[25,24,42,34],'text_anchor':anchor}))

    def test_tiled_label_requires_a_separate_nearby_symbol(self):
        item = {"bbox": [100, 100, 120, 114],
                "text_anchor": {"bbox": [126, 98, 146, 114], "source": "tile"}}
        self.assertTrue(tile_binding_credible(item))
        item["bbox"] = [102, 30, 122, 44]
        self.assertFalse(tile_binding_credible(item))
        item["bbox"] = [128, 100, 148, 114]
        self.assertFalse(tile_binding_credible(item))
        item["text_anchor"].pop("source")
        self.assertTrue(tile_binding_credible(item))

    def detect(self, image, texts, **settings):
        return MorphDetector(settings).__call__(image, texts)

    def test_one_capacitor_is_recovered_with_footprint_and_pins(self):
        detections = self.detect(capacitor_sheet(), [text_of("C9", [100, 90, 140, 125])])
        self.assertEqual(len(detections), 1)
        item = detections[0]
        self.assertEqual(item["designator"], "C9")
        self.assertEqual(item["type"], "c")
        self.assertEqual(item["orientation"], "v")
        self.assertEqual(item["bbox"], [51.5, 97.5, 67.5, 117.5])
        self.assertEqual([p["point"] for p in item["pins"]],
                         [(59.5, 127.5), (59.5, 87.5)])

    def test_a_horizontal_inductor_reads_its_axis_off_the_coil_not_the_label(self):
        # The official inductors carry a diagonal label (26 px right, 11 px up), so
        # the offset rule's `dx >= dy` picks "v" for a symbol drawn horizontally --
        # 5 of the 5 official inductors. The body-elongation rule is what recovers
        # them, and the centre is the ink box midpoint (60, 60), not body_centre.
        item = self.detect(inductor_sheet(), [text_of("L1", [71, 43, 101, 55])])[0]
        self.assertEqual(item["type"], "l")
        self.assertEqual(item["orientation"], "h")
        self.assertEqual(item["bbox"], [43.0, 57.0, 77.0, 63.0])
        self.assertEqual([p["point"] for p in item["pins"]],
                         [(40.0, 60.0), (80.0, 60.0)])

    def test_adaptive_output_box_keeps_the_wire_mask_box(self):
        item = self.detect(capacitor_sheet(), [text_of("C9", [100, 90, 140, 125])],
                           adaptive_footprint=True)[0]
        self.assertEqual(item["bbox"], [51.5, 97.5, 67.5, 117.5])
        self.assertEqual(item["output_bbox"], [42.5, 86.5, 76.5, 128.5])

    def test_inductor_binds_nearby_value_text(self):
        item = self.detect(inductor_sheet(), [
            text_of("L1", [71, 43, 101, 55]),
            text_of("3.3uH", [74, 70, 120, 84]),
        ])[0]
        self.assertEqual(item["value"], "3.3uH")

    def test_a_capacitor_keeps_the_offset_rule_though_its_plates_are_wide(self):
        # The plates span 48 px across a 16 px tall cluster, so body_axis *would*
        # say "h" and flip the footprint. The capacitor must not be in
        # BODY_AXIS_TYPES, or this returns a horizontal 20x16 box instead of 16x20.
        item = self.detect(capacitor_sheet(), [text_of("C9", [100, 90, 140, 125])])[0]
        self.assertEqual(item["orientation"], "v")
        self.assertEqual(item["bbox"], [51.5, 97.5, 67.5, 117.5])
        self.assertEqual(body_axis([0.0, 0.0, 48.0, 16.0]), "h")

    def test_a_symbol_with_no_readable_designator_is_dropped_not_invented(self):
        # The designator IS the dictionary key in the grader, so a wrong id costs
        # a false positive and cannot recover the miss.
        self.assertEqual(self.detect(capacitor_sheet(), []), [])

    def test_a_vocabulary_only_designator_is_dropped_not_emitted(self):
        """``SW1`` is recognised as ``switch`` but has no footprint, so no component.

        Emitting it with a guessed box would be an FP *and* an FN, which is
        strictly worse than the FN alone.
        """
        self.assertEqual(self.detect(capacitor_sheet(), [text_of("SW1", [100, 90, 140, 125])]), [])

    def test_an_unemittable_designator_cannot_steal_a_cluster_from_a_real_one(self):
        """The drop happens *before* the one-to-one assignment, not after it.

        ``SW1`` is placed closer to the symbol than ``C9``: left in the pool it
        would win the cluster, starve the capacitor, and then crash the footprint
        lookup. Filtering first is what makes completing the vocabulary safe.
        """
        texts = [text_of("C9", [100, 60, 140, 88]), text_of("SW1", [62, 95, 92, 108])]
        detections = self.detect(capacitor_sheet(), texts)
        self.assertEqual([d["type"] for d in detections], ["c"])
        self.assertEqual(detections[0]["designator"], "C9")

    def test_a_value_is_left_none_when_none_is_present(self):
        item = self.detect(capacitor_sheet(), [text_of("C9", [100, 90, 140, 125])])[0]
        self.assertIsNone(item["value"])

    def test_a_nearby_value_string_is_bound(self):
        texts = [text_of("C9", [100, 90, 140, 125]), text_of("100nF", [100, 130, 170, 160])]
        item = self.detect(capacitor_sheet(), texts)[0]
        self.assertEqual(item["value"], "100nF")

    def test_a_pin_number_is_never_mistaken_for_a_value(self):
        # "1" has no letter, so VALUE_LIKE rejects it; only values carry letters.
        texts = [text_of("C9", [100, 90, 140, 125]), text_of("1", [100, 130, 110, 145])]
        self.assertIsNone(self.detect(capacitor_sheet(), texts)[0]["value"])

    def test_an_ic_body_needs_its_designator_and_a_real_rectangle(self):
        # No rectangle in this sheet, so the U designator has nothing to claim.
        self.assertEqual(self.detect(capacitor_sheet(), [text_of("U1", [100, 90, 140, 125])]), [])

    def test_detections_come_back_in_reading_order(self):
        image = capacitor_sheet(width=340, centre=60)
        second = capacitor_sheet(width=340, centre=220)
        image = np.where(second == 0, second, image)
        texts = [text_of("C9", [100, 90, 140, 125]), text_of("C2", [260, 90, 300, 125])]
        items = self.detect(image, texts)
        self.assertEqual([i["designator"] for i in items], ["C9", "C2"])

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            MorphDetector({"min_wire_length": 1})
        with self.assertRaises(ValueError):
            MorphDetector({"body_extent_ratio": 0.0})


class PartLibraryTests(unittest.TestCase):
    def test_full_part_labels_do_not_swallow_short_designators(self):
        lookup = {name.upper(): name for name in
                  ("U1", "USB1", "SW1", "OUT", "IP5306-4.35V", "XB7608A")}
        for label in ("U1", "USB1", "SW1", "OUT"):
            self.assertFalse(is_known_part_label(label, lookup))
        for label in ("IP5306-4.35V", "xb7608a"):
            self.assertTrue(is_known_part_label(label, lookup))

    def write_library(self, payload):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(payload, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_an_empty_library_is_rejected(self):
        with self.assertRaises(ValueError):
            _load_part_numbers(self.write_library({}))

    def test_a_recognised_part_number_is_snapped_to_the_library_spelling(self):
        path = self.write_library({"AMS1117-3.3": {"pins": []}})
        detector = MorphDetector({}, part_library=path)
        self.assertEqual(detector._snap({"text": "ams1117-3.3"}), "AMS1117-3.3")

    def test_an_unrecognised_part_number_is_rejected_rather_than_guessed(self):
        path = self.write_library({"AMS1117-3.3": {"pins": []}})
        detector = MorphDetector({}, part_library=path)
        self.assertIsNone(detector._snap({"text": "ZZ9999"}))

    def test_without_a_library_a_part_number_is_passed_through_unchanged(self):
        self.assertEqual(MorphDetector({})._snap({"text": "anything"}), "anything")

    def test_known_part_name_beats_nearby_pin_number(self):
        path = self.write_library({"TYPE-C 6P(073)": {"pins": []}})
        detector = MorphDetector({"value_max_gap": 60}, part_library=path)
        box = {"type": "box", "bbox": [100, 100, 220, 220],
               "text_anchor": text_of("USB1", [100, 80, 140, 100])}
        candidates = [text_of("A12", [120, 120, 150, 140]),
                      text_of("TYPE-C 6P(073)", [210, 200, 315, 220])]
        detector._bind_text_fields([box], candidates, set())
        self.assertEqual(box["name"], "TYPE-C 6P(073)")

    def test_diode_and_led_bind_visible_part_names(self):
        detector = MorphDetector({"value_max_gap": 60})
        items = [
            {"type": "d", "bbox": [100, 100, 140, 140],
             "text_anchor": text_of("D1", [100, 80, 125, 98])},
            {"type": "led", "bbox": [250, 100, 290, 140],
             "text_anchor": text_of("LED1", [250, 80, 290, 98])},
        ]
        candidates = [text_of("SS34", [100, 145, 140, 160]),
                      text_of("NCD0805R1", [250, 145, 340, 160])]
        detector._bind_text_fields(items, candidates, set())
        self.assertEqual([item["name"] for item in items], ["SS34", "NCD0805R1"])

    def test_header_label_requires_a_close_rectangle(self):
        detector = MorphDetector({"rectangle_max_gap": 120})
        label = text_of("H1", [100, 80, 125, 100])
        near = [95, 105, 155, 205]
        far = [180, 150, 240, 250]
        self.assertEqual(detector._assign_rectangles([label], [far], set()), [])
        self.assertEqual(detector._assign_rectangles([label], [near], set()), [(label, 0)])

    def test_value_below_its_label_beats_nearer_neighbour_column(self):
        detector = MorphDetector({"value_max_gap": 60, "value_column_weight": 1.0})
        capacitor = {"type": "c", "bbox": [220, 260, 260, 300],
                     "text_anchor": text_of("C1", [216, 225, 247, 250])}
        resistor = {"type": "r", "bbox": [285, 341, 338, 362],
                    "text_anchor": text_of("R4", [282, 318, 316, 343])}
        candidates = [text_of("470nF", [216, 304, 279, 329]),
                      text_of("104", [283, 370, 323, 394])]
        detector._bind_text_fields([capacitor, resistor], candidates, set())
        self.assertEqual(capacitor["value"], "470nF")
        self.assertEqual(resistor["value"], "104")

    def test_numeric_passive_value_is_not_given_to_ic(self):
        detector = MorphDetector({"numeric_passive_values": True})
        resistor = {"type": "r", "bbox": [280, 340, 340, 360],
                    "text_anchor": text_of("R4", [280, 315, 320, 340])}
        ic = {"type": "box", "bbox": [350, 315, 450, 400],
              "text_anchor": text_of("U1", [350, 290, 390, 315])}
        detector._bind_text_fields([resistor, ic], [text_of("104", [282, 365, 322, 390])], set())
        self.assertEqual(resistor["value"], "104")
        self.assertIsNone(ic["name"])

    def test_joined_decimal_ocr_run_has_separate_label_and_value_boxes(self):
        from pcb_plan1.segment import split_joined_decimal_value
        label, value = split_joined_decimal_value(
            text_of("LED12.2uH", [100, 50, 190, 70]))
        self.assertEqual((label["text"], value["text"]), ("LED1", "2.2uH"))
        self.assertEqual(label["bbox"][2], value["bbox"][0])
        self.assertIsNone(split_joined_decimal_value(
            text_of("LED12", [100, 50, 150, 70])))


    def test_red_ic_outline_beats_green_wire_rectangle(self):
        red = np.zeros((160, 180), dtype=np.uint8)
        red[30:33, 30:111] = 1
        red[100:103, 30:111] = 1
        red[30:103, 30:33] = 1
        red[30:103, 108:111] = 1
        candidates = [[10, 10, 130, 120], [30, 30, 110, 102]]
        self.assertGreater(_rectangle_red_score(red, candidates[1]),
                           _rectangle_red_score(red, candidates[0]))
        pairs = MorphDetector({})._assign_rectangles(
            [text_of("U1", [25, 20, 45, 35])], candidates, set(), red)
        self.assertEqual(pairs[0][1], 1)

    def test_clear_header_beats_red_side_pin_number_in_either_order(self):
        red = np.zeros((200, 240), dtype=bool)
        red[100:110, 75:95] = True
        header = text_of("U7", [140, 20, 160, 35])
        pin = text_of("XL12", [75, 100, 95, 110])
        rect = [90, 60, 220, 180]
        for texts in ([header, pin], [pin, header]):
            used = set()
            self.assertEqual(MorphDetector({})._assign_rectangles(
                texts, [rect], used, red), [(header, 0)])
            self.assertEqual(used, {0})

    def test_red_side_reference_retains_fallback_without_credible_header(self):
        red = np.zeros((200, 240), dtype=bool)
        red[100:110, 75:95] = True
        side = text_of("U7", [75, 100, 95, 110])
        weak_header = text_of("U8", [140, 20, 160, 35], score=0.4)
        rect = [90, 60, 220, 180]
        detector = MorphDetector({})
        for texts in ([side], [side, weak_header]):
            self.assertEqual(detector._assign_rectangles(
                texts, [rect], set(), red), [(side, 0)])

    def test_uncoloured_side_label_keeps_distance_matching(self):
        header = text_of("U7", [140, 20, 160, 35])
        side = text_of("U8", [75, 100, 95, 110])
        for red in (None, np.zeros((200, 240), dtype=bool)):
            self.assertEqual(MorphDetector({})._assign_rectangles(
                [header, side], [[90, 60, 220, 180]], set(), red), [(side, 0)])

    def test_below_body_headers_keep_one_to_one_ownership(self):
        red = np.zeros((260, 450), dtype=bool)
        red[100:110, 75:95] = True
        red[100:110, 275:295] = True
        texts = [text_of("U1", [140, 195, 160, 210]),
                 text_of("U2", [340, 195, 360, 210]),
                 text_of("XL12", [75, 100, 95, 110]),
                 text_of("XL13", [275, 100, 295, 110])]
        rects = [[90, 60, 220, 180], [290, 60, 420, 180]]
        pairs = MorphDetector({})._assign_rectangles(texts, rects, set(), red)
        self.assertEqual([(text["text"], index) for text, index in pairs],
                         [("U1", 0), ("U2", 1)])

    def test_unaligned_header_does_not_displace_side_reference(self):
        red = np.zeros((240, 350), dtype=bool)
        red[100:110, 75:95] = True
        side = text_of("U1", [75, 100, 95, 110])
        neighbour = text_of("U2", [250, 20, 270, 35])
        pairs = MorphDetector({})._assign_rectangles(
            [side, neighbour], [[90, 60, 220, 180]], set(), red)
        self.assertEqual(pairs, [(side, 0)])


if __name__ == "__main__":
    unittest.main()
