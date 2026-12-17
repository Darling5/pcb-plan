"""Topology kernel regressions. Synthetic geometry only: no model, no real scores."""
import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcb_plan1.topology import build_graph  # noqa: E402


def pins_at(points):
    """Build components/pins for connector-style single-pin parts at given points."""
    components, pins = {}, {}
    for index, (point, direction) in enumerate(points, 1):
        cid = f"J{index}"
        x, y = point
        components[cid] = {"type": "connector", "name": None, "value": None,
                           "bbox": [x - 1, y - 1, x + 1, y + 1]}
        entry = {"pinname": "1", "point": {"x": x, "y": y}}
        if direction is not None:
            entry["direction"] = list(direction)
        pins[cid] = {"pin_1": entry}
    return components, pins


def perception(points, wires, junctions=None, logical_groups=None, size=(200, 200),
               connectors=None):
    components, pins = pins_at(points)
    return {
        "coordinate_system": "image_top_left",
        "image_size": list(size),
        "components": components,
        "pins": pins,
        "wires": [[list(a), list(b)] for a, b in wires],
        "connectors": [[list(a), list(b)] for a, b in (connectors or [])],
        "junctions": junctions or [],
        "logical_groups": logical_groups or [],
    }


def net_of(output, ref):
    for name, net in output["nets"].items():
        if ref in net["hyperGraph"]:
            return name
    return None


class TopologyTests(unittest.TestCase):
    def graph(self, raw, **kwargs):
        return build_graph(raw, **kwargs)

    def test_connectivity_bridge_does_not_become_serialized_edge(self):
        raw = perception([((10, 50), None), ((190, 50), None)],
                         [((10, 50), (80, 50)), ((120, 50), (190, 50))],
                         connectors=[((80, 50), (120, 50))])
        original = copy.deepcopy(raw)
        output, _ = self.graph(raw, edge_policy="input", snap=0)
        self.assertEqual(len(output["nets"]), 1)
        edges = list(output["nets"]["NET_0001"]["edges"].values())
        self.assertEqual(edges, [[{"x": 10.0, "y": 149.0},
                                  {"x": 80.0, "y": 149.0}],
                                 [{"x": 120.0, "y": 149.0},
                                  {"x": 190.0, "y": 149.0}]])
        self.assertEqual(raw, original)

    def test_connector_branch_cuts_only_under_explicit_split_policy(self):
        raw = perception([((10, 50), None), ((190, 50), None),
                          ((100, 10), None)],
                         [((10, 50), (190, 50))],
                         connectors=[((100, 10), (100, 50))])
        kept, _ = self.graph(raw, edge_policy="input", snap=0)
        split, _ = self.graph(raw, edge_policy="split", snap=0)
        self.assertEqual(len(kept["nets"]), 1)
        self.assertEqual(len(split["nets"]), 1)
        self.assertEqual(kept["nets"]["NET_0001"]["hyperGraph"],
                         split["nets"]["NET_0001"]["hyperGraph"])
        self.assertEqual(len(kept["nets"]["NET_0001"]["edges"]), 1)
        self.assertEqual(len(split["nets"]["NET_0001"]["edges"]), 2)

    # --- basic connectivity -------------------------------------------------
    def test_coordinate_update_reassigns_pin_between_existing_regions(self):
        raw = perception([((50, 50), None), ((150, 50), None), ((150, 80), None)],
                         [((10, 50), (190, 50)), ((10, 80), (190, 80))])
        original = copy.deepcopy(raw)
        before, _ = self.graph(raw)
        updated = copy.deepcopy(raw)
        updated["pins"]["J1"]["pin_1"]["point"] = {"x": 50, "y": 80}
        after, _ = self.graph(updated)
        self.assertEqual(net_of(before, "J1.1"), net_of(before, "J2.1"))
        self.assertNotEqual(net_of(before, "J1.1"), net_of(before, "J3.1"))
        self.assertEqual(net_of(after, "J1.1"), net_of(after, "J3.1"))
        self.assertNotEqual(net_of(after, "J1.1"), net_of(after, "J2.1"))
        self.assertEqual(raw, original)
        self.assertEqual(updated["wires"], raw["wires"])
        self.assertEqual(sum(len(n["edges"]) for n in before["nets"].values()), 2)
        self.assertEqual(sum(len(n["edges"]) for n in after["nets"].values()), 2)

    def test_coordinate_update_can_detach_without_losing_old_network(self):
        raw = perception([((50, 50), None), ((100, 50), None), ((150, 50), None)],
                         [((10, 50), (190, 50))])
        before, _ = self.graph(raw)
        updated = copy.deepcopy(raw)
        updated["pins"]["J1"]["pin_1"]["point"] = {"x": 50, "y": 70}
        after, _ = self.graph(updated)
        self.assertEqual(len(before["nets"]), 1)
        self.assertEqual(len(after["nets"]), 2)
        self.assertNotEqual(net_of(after, "J1.1"), net_of(after, "J2.1"))
        self.assertEqual(net_of(after, "J2.1"), net_of(after, "J3.1"))
        self.assertEqual(after["nets"][net_of(after, "J1.1")]["edges"], {})
        self.assertEqual(len(after["nets"][net_of(after, "J2.1")]["edges"]), 1)
        self.assertEqual(updated["wires"], raw["wires"])

    def test_straight_wire_joins_two_pins(self):
        raw = perception([((10, 50), None), ((190, 50), None)], [((10, 50), (190, 50))])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(len(output["nets"]["NET_0001"]["edges"]), 1)
        self.assertEqual(report["counts"]["nets"], 1)

    def test_t_junction_defaults_to_connected(self):
        raw = perception([((10, 50), None), ((90, 50), None), ((50, 10), None)],
                         [((10, 50), (90, 50)), ((50, 10), (50, 50))])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)

    def test_collinear_overlap_touching_endpoint_is_connected(self):
        raw = perception([((10, 50), None), ((90, 50), None)],
                         [((10, 50), (50, 50)), ((30, 50), (90, 50))])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)

    def test_shared_endpoint_is_connected(self):
        raw = perception([((10, 50), None), ((10, 90), None)],
                         [((10, 50), (10, 70)), ((10, 70), (10, 90))])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)

    # --- crossings ----------------------------------------------------------
    def test_unmarked_interior_crossing_stays_disconnected(self):
        raw = perception([((10, 50), None), ((190, 50), None), ((100, 10), None), ((100, 190), None)],
                         [((10, 50), (190, 50)), ((100, 10), (100, 190))])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 2)
        self.assertTrue(any(w["type"] == "unresolved_crossing" for w in report["warnings"]))

    def test_explicit_junction_marker_connects_crossing(self):
        raw = perception([((10, 50), None), ((190, 50), None), ((100, 10), None), ((100, 190), None)],
                         [((10, 50), (190, 50)), ((100, 10), (100, 190))],
                         [{"point": [100, 50], "connected": True}])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)

    def test_explicit_disconnection_overrides_endpoint_touch(self):
        raw = perception([((10, 50), None), ((50, 190), None)],
                         [((10, 50), (190, 50)), ((50, 50), (50, 190))],
                         [{"point": [50, 50], "connected": False}])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 2)
        self.assertTrue(any(w["type"] == "explicit_disconnection" for w in report["warnings"]))

    def test_unconnected_cross_preserves_each_collinear_track(self):
        raw = perception([((10, 50), None), ((190, 50), None),
                          ((100, 10), None), ((100, 190), None)],
                         [((10, 50), (100, 50)), ((100, 50), (190, 50)),
                          ((100, 10), (100, 50)), ((100, 50), (100, 190))],
                         [{"point": [100, 50], "connected": False}])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 2)
        self.assertEqual(sum(len(net["edges"]) for net in output["nets"].values()), 4)

    def test_nearby_cross_marker_does_not_override_another_junction(self):
        raw = perception([((10, 50), None), ((190, 50), None),
                          ((110, 10), None)],
                         [((10, 50), (190, 50)), ((110, 10), (110, 50))],
                         [{"point": [100, 50], "connected": False}])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)

    def test_conflicting_junction_markers_are_fatal(self):
        raw = perception([((10, 50), None), ((190, 50), None)],
                         [((10, 50), (190, 50)), ((100, 10), (100, 190))],
                         [{"point": [100, 50], "connected": True},
                          {"point": [100, 50], "connected": False}])
        with self.assertRaises(ValueError):
            self.graph(raw)

    # --- pins ---------------------------------------------------------------
    def test_single_pin_net_is_legal(self):
        raw = perception([((20, 20), None)], [])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(output["nets"]["NET_0001"]["edges"], {})
        self.assertEqual(report["pin_attachments"]["J1.1"], "isolated")

    def test_coincident_pins_merge_without_a_wire(self):
        raw = perception([((20, 20), None), ((20, 20), None)], [])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(output["nets"]["NET_0001"]["hyperGraph"], "(J1.1,J2.1)")

    def test_coincident_pins_on_one_wire_join_that_net(self):
        raw = perception([((60, 50), None), ((60, 50), None)],
                         [((10, 50), (190, 50))])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(len(output["nets"]["NET_0001"]["edges"]), 1)

    def test_nearby_pins_are_not_merged_by_snap(self):
        raw = perception([((20, 20), None), ((21, 20), None)], [])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 2)

    def test_typed_led_contacts_absorb_small_raster_offsets(self):
        raw = perception([((10, 20), None), ((10.8, 20), None),
                          ((50, 20), None), ((56, 24), None)], [])
        for cid, kind in (("J1", "led"), ("J2", "gnd"),
                          ("J3", "led"), ("J4", "box")):
            raw["components"][cid]["type"] = kind
        output, _ = self.graph(raw)
        self.assertEqual(net_of(output, "J1.1"), net_of(output, "J2.1"))
        self.assertEqual(net_of(output, "J3.1"), net_of(output, "J4.1"))
        self.assertNotEqual(net_of(output, "J1.1"), net_of(output, "J3.1"))

    def test_direct_capacitor_ground_contact_does_not_bridge_a_nearby_wire(self):
        raw = perception([((20, 20), None), ((21.6, 20), None),
                          ((20, 12), None)], [((20, 12), (80, 12))])
        raw["components"]["J1"]["type"] = "c"
        raw["components"]["J2"]["type"] = "gnd"
        output, _ = self.graph(raw)
        self.assertEqual(net_of(output, "J1.1"), net_of(output, "J2.1"))
        self.assertNotEqual(net_of(output, "J1.1"), net_of(output, "J3.1"))

    def test_resistor_contacts_are_type_limited(self):
        raw = perception([((10, 20), None), ((14, 20), None),
                          ((50, 20), None), ((55, 20), None),
                          ((90, 20), None), ((91, 20), None)], [])
        for cid, kind in (("J1", "r"), ("J2", "box"),
                          ("J3", "r"), ("J4", "net_input"),
                          ("J5", "r"), ("J6", "gnd")):
            raw["components"][cid]["type"] = kind
        output, _ = self.graph(raw)
        self.assertEqual(net_of(output, "J1.1"), net_of(output, "J2.1"))
        self.assertEqual(net_of(output, "J3.1"), net_of(output, "J4.1"))
        self.assertNotEqual(net_of(output, "J5.1"), net_of(output, "J6.1"))

    def test_switch_contacts_and_open_terminals(self):
        raw = perception([((10, 20), None), ((11, 20), None),
                          ((50, 20), None), ((51, 20), None),
                          ((90, 20), None)], [])
        for cid, kind in (("J1", "r"), ("J2", "switch"),
                          ("J3", "gnd"), ("J4", "switch"),
                          ("J5", "switch")):
            raw["components"][cid]["type"] = kind
        output, _ = self.graph(raw)
        self.assertEqual(net_of(output, "J1.1"), net_of(output, "J2.1"))
        self.assertEqual(net_of(output, "J3.1"), net_of(output, "J4.1"))
        self.assertIsNone(net_of(output, "J5.1"))
        self.assertIn("pin_1", output["pins"]["J5"])
        self.assertEqual(len(output["nets"]), 2)

    def test_typed_near_contact_respects_explicit_disconnection(self):
        raw = perception([((50, 50), None), ((50.8, 50), None)],
                         [((10, 50), (90, 50)), ((50, 10), (50, 90))],
                         [{"point": [50, 50], "connected": False}])
        raw["components"]["J1"]["type"] = "led"
        raw["components"]["J2"]["type"] = "gnd"
        output, _ = self.graph(raw)
        self.assertNotEqual(net_of(output, "J1.1"), net_of(output, "J2.1"))

    def test_coincident_pins_do_not_bridge_explicit_disconnection(self):
        raw = perception([((50, 50), None), ((50, 50), None)],
                         [((10, 50), (190, 50)), ((50, 10), (50, 190))],
                         [{"point": [50, 50], "connected": False}])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 2)
        self.assertTrue(any(w["type"] == "coincident_pins_blocked_by_disconnection"
                            for w in report["warnings"]))

    def test_pin_near_two_disjoint_wires_stays_unattached(self):
        raw = perception([((50, 50), None)],
                         [((10, 50), (49, 50)), ((51, 50), (190, 50))])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(report["pin_attachments"]["J1.1"], "unattached")
        self.assertTrue(any(w["type"] == "ambiguous_pin_attachment" for w in report["warnings"]))

    def test_direction_breaks_the_tie_between_two_regions(self):
        # Two vertically separate tracks; the pin sits on the lower one and points down.
        raw = perception([((50, 50), (0, 1))],
                         [((10, 49), (90, 49)), ((10, 51), (90, 51))], size=(120, 120))
        output, report = self.graph(raw, snap=1.2)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(report["pin_attachments"]["J1.1"], "attached")

    def test_wire_without_pins_is_reported_not_scored(self):
        raw = perception([], [((10, 10), (90, 10))])
        output, report = self.graph(raw)
        self.assertEqual(output["nets"], {})
        self.assertTrue(any(w["type"] == "orphan_wires" for w in report["warnings"]))

    # --- connectors (connectivity-only pieces) ------------------------------
    def test_a_connector_joins_a_pin_but_is_never_emitted_as_an_edge(self):
        # The wire stops at (10, 50); the pin sits at (30, 50) with a short piece
        # of ink between them. That piece is what the junction cut produced below
        # ``min_segment_length``. It must connect, and it must not be reported.
        raw = perception([((30, 50), None)], [((10, 50), (10, 90))],
                         connectors=[((10, 50), (30, 50))])
        output, report = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        net = output["nets"]["NET_0001"]
        self.assertEqual(net["hyperGraph"], "(J1.1)")
        self.assertEqual(len(net["edges"]), 1)          # only the real wire
        self.assertEqual(report["counts"]["wires"], 1)
        self.assertEqual(report["counts"]["connectors"], 1)

    def test_a_connector_without_pins_is_not_an_orphan_wire(self):
        raw = perception([], [((10, 10), (10, 50))],
                         connectors=[((10, 50), (10, 90))])
        output, report = self.graph(raw)
        self.assertEqual(output["nets"], {})
        self.assertEqual(report["counts"]["orphan_wires"], 1)   # the real wire only

    def test_a_malformed_connector_is_fatal(self):
        raw = perception([], [])
        raw["connectors"] = [[[1, 2], [3]]]
        with self.assertRaises(ValueError):
            self.graph(raw)

    # --- logical merge ------------------------------------------------------
    def test_logical_group_merges_physically_separate_pins(self):
        raw = perception([((10, 50), None), ((190, 150), None)], [],
                         logical_groups=[[["J1", "1"], ["J2", "1"]]])
        output, _ = self.graph(raw)
        self.assertEqual(len(output["nets"]), 1)
        self.assertEqual(output["nets"]["NET_0001"]["edges"], {})

    def test_logical_group_reference_must_exist(self):
        raw = perception([((10, 50), None)], [], logical_groups=[[["J9", "1"]]])
        with self.assertRaises(ValueError):
            self.graph(raw)

    # --- coordinates --------------------------------------------------------
    def test_point_and_box_y_modes_are_independent(self):
        raw = perception([((20, 10), None)], [], size=(100, 100))
        output, report = self.graph(raw)
        self.assertEqual(output["pins"]["J1"]["pin_1"]["point"]["y"], 89)
        # Boxes use box_y_mode independently: bbox is [19,9,21,11] => continuous H-y.
        self.assertEqual(output["components"]["J1"]["bbox"], [19, 89, 21, 91])
        self.assertEqual(report["y_mode"], "pixel_index")

        output, _ = self.graph(raw, y_mode="continuous")
        self.assertEqual(output["pins"]["J1"]["pin_1"]["point"]["y"], 90)

        output, _ = self.graph(raw, box_y_mode="pixel_index")
        self.assertEqual(output["components"]["J1"]["bbox"], [19, 88, 21, 90])

    def test_zero_length_wire_is_preserved(self):
        raw = perception([((20, 20), None)], [((20, 20), (20, 20))])
        output, _ = self.graph(raw)
        edge = output["nets"]["NET_0001"]["edges"]["edge_1"]
        self.assertEqual(edge[0], edge[1])

    # --- edge policy --------------------------------------------------------
    def test_split_policy_cuts_at_known_connection_nodes(self):
        raw = perception([((10, 50), None), ((90, 50), None), ((50, 10), None)],
                         [((10, 50), (90, 50)), ((50, 10), (50, 50))])
        output, _ = self.graph(raw, edge_policy="split")
        self.assertEqual(len(output["nets"]["NET_0001"]["edges"]), 3)

        output, _ = self.graph(raw, edge_policy="input")
        self.assertEqual(len(output["nets"]["NET_0001"]["edges"]), 2)

    # --- input validation ---------------------------------------------------
    def test_non_finite_coordinates_are_fatal(self):
        raw = perception([((20, 20), None)], [])
        raw["pins"]["J1"]["pin_1"]["point"]["x"] = float("nan")
        with self.assertRaises(ValueError):
            self.graph(raw)

    def test_reversed_bbox_is_fatal(self):
        raw = perception([((20, 20), None)], [])
        raw["components"]["J1"]["bbox"] = [30, 10, 10, 30]
        with self.assertRaises(ValueError):
            self.graph(raw)

    def test_unknown_coordinate_system_is_fatal(self):
        raw = perception([((20, 20), None)], [])
        raw["coordinate_system"] = "bottom_left"
        with self.assertRaises(ValueError):
            self.graph(raw)

    def test_bad_y_mode_and_edge_policy_are_fatal(self):
        raw = perception([((20, 20), None)], [])
        with self.assertRaises(ValueError):
            self.graph(raw, y_mode="center")
        with self.assertRaises(ValueError):
            self.graph(raw, edge_policy="guess")

    def test_net_ids_are_deterministic_and_resorted(self):
        raw = perception([((10, 50), None), ((190, 50), None), ((100, 10), None), ((100, 190), None)],
                         [((10, 50), (190, 50)), ((100, 10), (100, 190))])
        first = self.graph(copy.deepcopy(raw))[0]["nets"]
        second = self.graph(copy.deepcopy(raw))[0]["nets"]
        self.assertEqual(list(first), list(second))
        self.assertEqual(sorted(first), ["NET_0001", "NET_0002"])
        names = {name: net["hyperGraph"] for name, net in first.items()}
        # J1/J2 sit on the horizontal wire, J3/J4 on the vertical one.
        self.assertEqual(names["NET_0001"], "(J1.1,J2.1)")
        self.assertEqual(names["NET_0002"], "(J3.1,J4.1)")
        self.assertEqual(net_of(self.graph(raw)[0], "J3.1"), "NET_0002")


if __name__ == "__main__":
    unittest.main(verbosity=2)
