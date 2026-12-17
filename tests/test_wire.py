"""Wire-stage regressions. Synthetic ink only: no model, no real cases.

Every assertion here pins a *measured* decision recorded in ``wire.py``'s
docstrings, so a later "simplification" that quietly reverses one of them fails
loudly instead of silently costing accuracy on the official sheets.

The three bugs these tests exist for, all of which were silent:

1. A 4 px stroke whose bottom row is 2 px shorter came back as **two** runs, so
   the segment count roughly doubled (404 segments for 125 ground-truth edges).
2. ``diagonal_segments`` returned nothing at all, because a 45-degree stroke of
   length ``L`` has a bounding box of ``L/sqrt(2)`` and the filter demanded
   ``L``. ``diagonals: true`` and ``false`` scored byte-identically.
3. Clearing a component box without a pad left the rectangle outline's outer
   2 px alive -- the outline is thin (1-2 px) and long (352-762 px), so it passes
   both filters and was the largest source of spurious segments.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb_plan1.wire import (  # noqa: E402
    cut_runs, diagonal_segments, extract_segments, junction_dots,
    merge_collinear_runs, stroke_mask,
    _runs,
)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def sheet(height=300, width=300, colour=WHITE):
    return np.full((height, width, 3), colour, dtype=np.uint8)


def paint(image, x1, y1, x2, y2, colour=BLACK):
    """Half-open box, matching ``bbox`` semantics elsewhere in the project."""
    image[y1:y2, x1:x2] = colour
    return image


def stroke_mask_of(image):
    return stroke_mask(image, (), (), 60.0, -4, 60, 5, remove_text=False)


def spans(segments):
    """Segments as a sorted list of rounded endpoint tuples, for comparison."""
    return sorted(tuple(round(v, 3) for point in segment for v in point)
                  for segment in segments)


class JunctionDotTests(unittest.TestCase):
    def test_owned_regions_clear_small_symbol_without_mutating_image(self):
        image = sheet()
        paint(image, 100, 40, 103, 250)
        before = image.copy()
        settings = {"min_wire_length": 45}
        baseline = extract_segments(image, [], [], [], settings)
        trial = extract_segments(image, [], [], [], settings, owned_regions=[[98, 120, 105, 140]])
        self.assertTrue(baseline["mask"][120:140, 100:103].any())
        self.assertFalse(trial["mask"][120:140, 100:103].any())
        outside = extract_segments(image, [], [], [], settings, owned_regions=[[-20, -20, -10, -10]])
        np.testing.assert_array_equal(outside["mask"], baseline["mask"])
        np.testing.assert_array_equal(image, before)
        for box in ([0, 0, 0, 2], [0, 0, float("nan"), 2], [0, 0, 3]):
            with self.assertRaises(ValueError):
                extract_segments(image, [], [], [], settings, owned_regions=[box])

    def test_sparse_quadrant_noise_does_not_join_an_interior_crossing(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[40, 10:71] = 1
        mask[10:71, 40] = 1
        mask[43, 43] = 1
        horizontal = [{"a": 10, "b": 70, "fixed": 40, "thickness": 1}]
        vertical = [{"a": 10, "b": 70, "fixed": 40, "thickness": 1}]
        self.assertEqual(junction_dots(mask, horizontal, vertical, 8),
                         [{"point": [40.0, 40.0], "connected": False}])
        mask[36:45, 36:45] = 1
        self.assertEqual(junction_dots(mask, horizontal, vertical, 8),
                         [{"point": [40.0, 40.0], "connected": True}])

    def test_endpoint_t_remains_a_join_without_a_dot(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[40, 40:71] = 1
        mask[10:71, 40] = 1
        horizontal = [{"a": 40, "b": 70, "fixed": 40, "thickness": 1}]
        vertical = [{"a": 10, "b": 70, "fixed": 40, "thickness": 1}]
        self.assertEqual(junction_dots(mask, horizontal, vertical, 8), [])


class RunExtractionTests(unittest.TestCase):
    def test_a_four_pixel_stroke_is_one_run_not_two(self):
        """The measured bug: the bottom row is shorter, so grouping splits it.

        The wire occupies rows 100-103; row 103 stops 2 px earlier. Without
        merging this returns two runs, and the segment count then roughly doubles
        downstream (404 segments for 125 ground-truth edges in official case 1).
        """
        image = sheet()
        paint(image, 40, 100, 200, 103)
        paint(image, 40, 103, 198, 104)          # bottom row, 2 px shorter
        runs = _runs(stroke_mask_of(image), True, 60, 5)
        self.assertEqual(len(runs), 1)
        # The merged centre is the **length weighted mean of the group medians**,
        # not the ink centroid, so it can sit ~0.5 px off the true 101.5. That
        # half pixel is deliberate: it costs a tenth of the 5 px endpoint budget
        # and buys an order-of-magnitude simpler merge.
        self.assertAlmostEqual(runs[0]["fixed"], 101.5, delta=1.0)
        # ``_orientation_segments`` opens with a 60 px kernel whose anchor shifts
        # the recovered span by a pixel; the contract that matters here is that
        # there is ONE run covering roughly the painted extent.
        self.assertAlmostEqual(runs[0]["b"] - runs[0]["a"] + 1, 160, delta=2)

    def test_merged_fixed_is_the_centreline_not_an_edge(self):
        """The official metric compares endpoints, so an edge-of-stroke
        centreline already spends 1-2 px of the 5 px budget."""
        runs = [{"a": 0, "b": 100, "fixed": 100, "thickness": 2},
                {"a": 0, "b": 100, "fixed": 102, "thickness": 2}]
        merged = merge_collinear_runs(runs, max_gap=2)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["fixed"], 101)

    def test_parallel_runs_that_do_not_overlap_stay_separate(self):
        """Two collinear wires meeting end-to-end are two ground-truth edges."""
        runs = [{"a": 0, "b": 50, "fixed": 100, "thickness": 2},
                {"a": 80, "b": 130, "fixed": 100, "thickness": 2}]
        self.assertEqual(len(merge_collinear_runs(runs, max_gap=2)), 2)

    def test_runs_further_apart_than_max_gap_stay_separate(self):
        runs = [{"a": 0, "b": 100, "fixed": 100, "thickness": 2},
                {"a": 0, "b": 100, "fixed": 110, "thickness": 2}]
        self.assertEqual(len(merge_collinear_runs(runs, max_gap=2)), 2)

    def test_merging_is_transitive(self):
        """Union-find, not one pass: A+B can bring the result next to C."""
        runs = [{"a": 0, "b": 100, "fixed": 100, "thickness": 2},
                {"a": 0, "b": 100, "fixed": 101, "thickness": 2},
                {"a": 0, "b": 100, "fixed": 102, "thickness": 2}]
        self.assertEqual(len(merge_collinear_runs(runs, max_gap=2)), 1)


class CutTests(unittest.TestCase):
    def horizontal(self, a, b, fixed=100):
        return {"a": a, "b": b, "fixed": fixed, "thickness": 4}

    def vertical(self, a, b, fixed=50):
        return {"a": a, "b": b, "fixed": fixed, "thickness": 4}

    def cut(self, *args, **kwargs):
        """``cut_runs`` returns ``[(segment, source), ...]``; split it for asserts.

        Note ``cut_runs`` cuts **both** orientations: a crossing also splits the
        perpendicular run. Tests that care about one axis must filter.
        """
        pairs = cut_runs(*args, **kwargs)
        return [segment for segment, _ in pairs], [source for _, source in pairs]

    def horizontals(self, segments):
        return [s for s in segments if abs(s[0][1] - s[1][1]) < 1e-9]

    def test_a_crossing_vertical_splits_a_horizontal_run(self):
        """This is the whole point: ground truth splits at every junction, and a
        merged run can never match the two edges it spans."""
        segments, _sources = self.cut([self.horizontal(0, 100)], [self.vertical(0, 200, 50)])
        pieces = self.horizontals(segments)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(spans(pieces),
                         [(0.0, 100.0, 50.0, 100.0), (50.0, 100.0, 100.0, 100.0)])

    def test_explicitly_open_cross_keeps_both_runs_whole(self):
        segments, _ = self.cut([self.horizontal(0, 100)],
                               [self.vertical(0, 200, 50)],
                               disconnected=[(50, 100)])
        self.assertEqual(len(segments), 2)
        self.assertEqual(spans(segments),
                         [(0.0, 100.0, 100.0, 100.0),
                          (50.0, 0.0, 50.0, 200.0)])

    def test_two_crossings_give_three_pieces(self):
        segments, _ = self.cut([self.horizontal(0, 100)],
                               [self.vertical(0, 200, 30), self.vertical(0, 200, 70)])
        self.assertEqual(len(self.horizontals(segments)), 3)

    def test_a_pin_on_the_stroke_cuts_it(self):
        segments, sources = self.cut([self.horizontal(0, 100)], [], [(50.0, 100.0)])
        self.assertEqual(len(segments), 2)
        self.assertIn("pin", sources)

    def test_a_pin_merely_near_the_stroke_does_not_cut_it(self):
        """The 15 px attachment tolerance is NOT a cutting tolerance.

        Reusing ``topology.snap`` (15 px) put 53 cuts on 59 runs in official
        case 1, and most of those pins were only *near* the stroke -- the cut
        landed on the stroke's perpendicular foot instead of at a real vertex.
        """
        segments, _ = self.cut([self.horizontal(0, 100)], [], [(50.0, 110.0)],
                               pin_perp_tol=2.0)
        self.assertEqual(len(segments), 1)

    def test_a_pin_at_the_run_end_adds_no_cut(self):
        segments, _ = self.cut([self.horizontal(0, 100)], [], [(0.0, 100.0)])
        self.assertEqual(len(segments), 1)

    def test_cuts_are_recorded_with_their_reason(self):
        segments, sources = self.cut([self.horizontal(0, 100)],
                                     [self.vertical(0, 200, 50)])
        self.assertEqual(len(sources), len(segments))
        # ``source`` is the reason for the piece's **start** coordinate, so each
        # run contributes one "endpoint" piece and one "junction" piece.
        self.assertEqual(sources.count("endpoint"), 2)
        self.assertEqual(sources.count("junction"), 2)

    def test_every_piece_reports_a_reason(self):
        segments, sources = self.cut([self.horizontal(0, 100)],
                                     [self.vertical(0, 200, 50)],
                                     [(20.0, 100.0)])
        self.assertEqual(len(segments), len(sources))
        self.assertTrue(all(s in ("endpoint", "junction", "pin") for s in sources))


class StrokeMaskTests(unittest.TestCase):
    def test_text_is_kept_by_default_because_removing_it_holes_the_wire(self):
        """Counter-intuitive but measured: text removal is for the *detector*.

        A label sitting on a wire punches a ~20 px hole, so one ground-truth edge
        comes back as two runs. Glyph strokes are 5-15 px and ``min_length`` is
        60, so the run-length filter already rejects them.
        """
        image = sheet()
        paint(image, 100, 100, 140, 104)                 # a wire
        paint(image, 110, 90, 130, 100)                  # a label sitting on it
        texts = [{"text": "GND", "bbox": [110.0, 90.0, 130.0, 100.0], "score": 0.99}]
        kept = stroke_mask(image, texts, (), 60.0, -4, 60, 5, remove_text=False)
        removed = stroke_mask(image, texts, (), 60.0, -4, 60, 5, remove_text=True)
        self.assertGreater(int(kept.sum()), int(removed.sum()))
        self.assertGreater(int(kept[95, 120]), 0)
        self.assertEqual(int(removed[95, 120]), 0)

    def test_a_box_is_cleared_with_its_pad(self):
        """The ground-truth box is drawn a couple of pixels inside its own stroke.

        The drawn outline occupies rows 50-53; the box's top edge is at row 52.
        Without a pad only rows 52+ are cleared, so the outline's outer 2 px
        survive -- thin (2 px) and long (200 px) is exactly what the run filter
        keeps, so it becomes spurious segments.
        """
        image = sheet()
        paint(image, 100, 50, 300, 54)                   # a long thin outline
        box = (100, 52, 300, 200)
        unpadded = stroke_mask(image, (), [box], 60.0, -4, 60, 5,
                               remove_text=False, box_pad=0.0)
        padded = stroke_mask(image, (), [box], 60.0, -4, 60, 5,
                             remove_text=False, box_pad=3.0)
        self.assertGreater(int(unpadded.sum()), 0)       # outer 2 px survived
        self.assertEqual(int(padded.sum()), 0)           # outline removed

    def test_a_box_too_small_to_matter_is_not_cleared(self):
        """A box smaller than ``min_length`` cannot produce a run the filter
        keeps, so clearing it buys nothing and can only cut a passing wire."""
        image = sheet()
        paint(image, 100, 100, 200, 104)
        mask = stroke_mask(image, (), [(110, 98, 126, 118)], 60.0, -4, 60, 5,
                           remove_text=False, box_pad=3.0, box_clear_min_extent=60.0)
        self.assertEqual(int(mask[102, 118]), 1)         # wire intact under the box

    def test_neutral_frame_keeps_only_unblocked_interior_green(self):
        image = np.full((120, 160, 3), 255, dtype=np.uint8)
        frame = (10, 10, 145, 105)
        paint(image, 10, 10, 146, 11, (127, 127, 127))
        paint(image, 10, 105, 146, 106, (127, 127, 127))
        paint(image, 10, 10, 11, 106, (127, 127, 127))
        paint(image, 145, 10, 146, 106, (127, 127, 127))
        paint(image, 20, 55, 136, 56, (80, 160, 80))
        paint(image, 20, 40, 136, 41, (200, 0, 0))
        overlap = (60, 20, 110, 90)
        settings = dict(remove_text=False, preserve_neutral_frame_green=True)
        mask = stroke_mask(image, boxes=[frame, overlap], **settings)
        np.testing.assert_array_equal(mask, stroke_mask(image, boxes=[overlap, frame], **settings))
        self.assertEqual(int(mask[55, 25]), 1)
        self.assertEqual(int(mask[55, 80]), 0)
        self.assertFalse(mask[10].any())
        self.assertFalse(mask[40].any())

        paint(image, 40, 10, 100, 11, (255, 255, 255))
        self.assertFalse(stroke_mask(image, boxes=[frame], **settings).any())

    def test_ink_is_background_relative(self):
        image = np.full((60, 60, 3), (245, 244, 239), dtype=np.uint8)
        paint(image, 10, 10, 50, 14, (40, 40, 40))
        mask = stroke_mask(image, (), (), 60.0, -4, 20, 5, remove_text=False)
        self.assertGreater(int(mask.sum()), 0)


class DiagonalTests(unittest.TestCase):
    def test_a_diagonal_is_found_even_though_its_bbox_is_shorter(self):
        """The silent no-op: a 45-degree stroke of length L has a bbox of
        L/sqrt(2), so demanding a bbox of L rejects every real diagonal."""
        image = sheet()
        for step in range(80):
            paint(image, 60 + step, 60 + step, 61 + step, 61 + step)
        mask = stroke_mask(image, (), (), 60.0, -4, 60, 5, remove_text=False)
        found = diagonal_segments(mask, 60, 5)
        self.assertEqual(len(found), 1)
        (x1, y1), (x2, y2) = found[0]
        self.assertAlmostEqual(x2 - x1, y2 - y1, delta=2.0)

    def test_an_axis_aligned_line_is_not_returned_as_a_diagonal(self):
        """Otherwise this stage would duplicate the axis-aligned output."""
        image = sheet()
        paint(image, 20, 100, 280, 104)
        mask = stroke_mask(image, (), (), 60.0, -4, 60, 5, remove_text=False)
        self.assertEqual(diagonal_segments(mask, 60, 5), [])

    def test_a_short_diagonal_is_rejected(self):
        image = sheet()
        for step in range(10):
            paint(image, 60 + step, 60 + step, 61 + step, 61 + step)
        mask = stroke_mask(image, (), (), 60.0, -4, 60, 5, remove_text=False)
        self.assertEqual(diagonal_segments(mask, 60, 5), [])


class ExtractSegmentsTests(unittest.TestCase):
    def test_explicit_intrinsic_body_exclusion_breaks_long_stubs_even_for_a_small_symbol(self):
        image = sheet(height=200, width=200)
        paint(image, 99, 10, 102, 190, colour=(0, 150, 0))
        paint(image, 90, 90, 111, 111, colour=(180, 0, 0))
        body = [90, 90, 111, 111]
        legacy = stroke_mask(image, (), [body], min_length=45, max_thickness=5,
                             remove_text=False, box_pad=0)
        intrinsic = stroke_mask(image, (), [body], min_length=45, max_thickness=5,
                                remove_text=False, box_pad=0, box_clear_min_extent=0)
        legacy_runs = _runs(legacy, False, 45, 5)
        intrinsic_runs = _runs(intrinsic, False, 45, 5)
        self.assertTrue(any(r["a"] < 90 and r["b"] > 110 for r in legacy_runs))
        self.assertFalse(any(r["a"] < 90 and r["b"] > 110 for r in intrinsic_runs))
        self.assertTrue(any(r["b"] < 90 for r in intrinsic_runs))
        self.assertTrue(any(r["a"] > 110 for r in intrinsic_runs))
        self.assertTrue((image[90:111, 90:111] == (180, 0, 0)).all())

    def test_anchor_already_near_a_rail_must_not_bridge_to_a_farther_one(self):
        from pcb_plan1.wire import pin_lead_segments
        image = sheet()
        paint(image, 20, 100, 280, 103)
        paint(image, 20, 140, 280, 143)
        paint(image, 148, 100, 151, 144)
        settings = {"min_wire_length": 60, "min_segment_length": 32, "remove_text": False}
        original = extract_segments(image, (), (), [], settings)
        # Legacy lead recovery deliberately skips near rails to seek another;
        # that policy is not appropriate for an additional power anchor.
        self.assertTrue(pin_lead_segments(original["mask"], [(149, 108)], 60, 5,
                                          rails=original["segments"]))
        result = extract_segments(image, (), (), [], settings, connectivity_anchors=[(149, 108)])
        self.assertEqual(result["segments"], original["segments"])
        self.assertEqual(result["connectors"], original["connectors"])
        self.assertEqual(result["counts"]["connectivity_anchor_leads"], 0)
        self.assertEqual(result["counts"]["connectivity_anchor_already_reachable"], 1)

    def test_connectivity_anchor_recovers_a_lead_without_splitting_output(self):
        image = sheet()
        paint(image, 20, 100, 280, 103)
        paint(image, 148, 100, 151, 130)
        settings = {"min_wire_length": 60, "min_segment_length": 32, "remove_text": False}
        original = extract_segments(image, (), (), [], settings)
        anchored = extract_segments(image, (), (), [], settings, connectivity_anchors=[(149, 128)] * 2)
        self.assertEqual(anchored["segments"], original["segments"])
        self.assertEqual(anchored["cut_sources"], original["cut_sources"])
        self.assertEqual(anchored["junctions"], original["junctions"])
        self.assertEqual(anchored["counts"]["connectivity_anchor_leads"], 1)
        self.assertEqual(len(anchored["connectors"]), len(original["connectors"]) + 1)

    def test_anchor_gap_and_explicit_disconnection_abstain(self):
        from unittest.mock import patch
        image = sheet()
        paint(image, 20, 100, 280, 103)
        paint(image, 148, 100, 151, 130)
        settings = {"min_wire_length": 60, "min_segment_length": 32, "remove_text": False}
        with patch("pcb_plan1.wire.junction_dots", return_value=[{"point": [149, 115], "connected": False}]):
            result = extract_segments(image, (), (), [], settings, connectivity_anchors=[(149, 128)])
            self.assertEqual(result["counts"]["connectivity_anchor_leads"], 0)
        image[113] = 255
        result = extract_segments(image, (), (), [], settings, connectivity_anchors=[(149, 128)])
        self.assertEqual(result["counts"]["connectivity_anchor_leads"], 0)

    def test_invalid_connectivity_anchor_is_rejected(self):
        for point in ((True, 1), (float("nan"), 1), (1,), (1, float("inf"))):
            with self.assertRaises(ValueError):
                extract_segments(sheet(), connectivity_anchors=[point])

    def test_a_dotted_cross_is_cut_into_four_pieces(self):
        image = sheet()
        paint(image, 20, 100, 280, 104)                  # horizontal
        paint(image, 148, 20, 152, 280)                  # vertical
        paint(image, 143, 95, 157, 109)                  # junction dot
        result = extract_segments(image, (), (), [], {"min_wire_length": 60})
        axis = [s for s in result["segments"]
                if abs(s[1][0] - s[0][0]) < 1e-9 or abs(s[1][1] - s[0][1]) < 1e-9]
        self.assertEqual(len(axis), 4)
        self.assertEqual(result["counts"]["axis_segments"], 4)

    def test_min_segment_length_drops_stubs(self):
        image = sheet()
        paint(image, 20, 100, 280, 104)
        paint(image, 148, 20, 152, 280)
        paint(image, 143, 95, 157, 109)
        kept = extract_segments(image, (), (), [], {"min_wire_length": 60,
                                                    "min_segment_length": 0})
        filtered = extract_segments(image, (), (), [], {"min_wire_length": 60,
                                                        "min_segment_length": 200})
        self.assertLess(len(filtered["segments"]), len(kept["segments"]))

    def test_the_dropped_stubs_come_back_as_connectors(self):
        # A junction cut leaves remainders that can be shorter than
        # ``min_segment_length`` while still being the only ink joining a pin to
        # its rail. They must not vanish: topology needs them for connectivity,
        # NetLineF1 must not see them as drawn edges.
        image = sheet()
        paint(image, 20, 100, 280, 104)
        paint(image, 148, 20, 152, 280)
        paint(image, 143, 95, 157, 109)
        filtered = extract_segments(image, (), (), [], {"min_wire_length": 60,
                                                        "min_segment_length": 200})
        self.assertEqual(filtered["segments"], [])
        self.assertEqual(len(filtered["connectors"]), 4)
        self.assertEqual(filtered["counts"]["dropped_short_segments"], 4)
        self.assertEqual(filtered["counts"]["kept_segments"], 0)

    def test_segments_and_connectors_partition_the_same_pieces(self):
        # The threshold only decides *which side* a piece lands on; it must never
        # change how many pieces exist.
        image = sheet()
        paint(image, 20, 100, 280, 104)
        paint(image, 148, 20, 152, 280)
        paint(image, 143, 95, 157, 109)
        reference = extract_segments(image, (), (), [], {"min_wire_length": 60,
                                                         "min_segment_length": 0})
        total = len(reference["segments"])
        self.assertEqual(total, 4)
        for limit in (0, 60, 200, 1000):
            result = extract_segments(image, (), (), [], {"min_wire_length": 60,
                                                          "min_segment_length": limit})
            self.assertEqual(len(result["segments"]) + len(result["connectors"]), total)
        self.assertEqual(len(reference["connectors"]), 0)

    def test_the_report_records_what_was_done(self):
        image = sheet()
        paint(image, 20, 100, 280, 104)
        result = extract_segments(image, (), (), [], {"min_wire_length": 60})
        self.assertIn("cut_sources", result)
        self.assertIn("remove_text", result)
        self.assertFalse(result["remove_text"])
        self.assertEqual(result["counts"]["horizontal_runs"], 1)

    def test_an_invalid_min_length_is_rejected(self):
        image = sheet()
        with self.assertRaises(ValueError):
            extract_segments(image, (), (), [], {"min_wire_length": 2})

    def test_an_invalid_max_thickness_is_rejected(self):
        image = sheet()
        with self.assertRaises(ValueError):
            extract_segments(image, (), (), [], {"max_wire_thickness": 0})

    def test_the_mask_is_returned_for_inspection(self):
        image = sheet()
        paint(image, 20, 100, 280, 104)
        result = extract_segments(image, (), (), [], {"min_wire_length": 60})
        self.assertEqual(result["mask"].shape, (300, 300))


if __name__ == "__main__":
    unittest.main()
