"""Development-only conversion of annotated truth to topology input.

This module is intentionally omitted from competition submission archives.
Production inference must not read annotations beside input images.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .edarace_bridge import _as_point, _pick, strip_pin_prefix


def perception_from_gt(gt: Dict[str, Any], width: int, height: int) -> Dict[str, Any]:
    """Convert y-up annotations to y-down perception for topology diagnostics."""
    components: Dict[str, Any] = {}
    for cid, comp in (gt.get("components") or {}).items():
        bbox = comp.get("bbox")
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        components[str(cid)] = {
            "type": comp.get("type"),
            "name": _pick(comp, ("Name", "name")),
            "value": _pick(comp, ("value", "Value")),
            "bbox": [x1, height - y2, x2, height - y1],
        }

    pins: Dict[str, Any] = {}
    for cid, group in (gt.get("pins") or {}).items():
        cid = str(cid)
        if cid not in components or not isinstance(group, dict):
            continue
        slot: Dict[str, Any] = {}
        for key, pin in group.items():
            if not isinstance(pin, dict):
                continue
            point = _as_point(pin.get("point"))
            if point is None:
                continue
            slot["pin_" + strip_pin_prefix(key)] = {
                "pinname": str(pin.get("pinname") or ""),
                "point": {"x": point[0], "y": height - point[1]},
            }
        if slot:
            pins[cid] = slot

    wires: List[List[List[float]]] = []
    for net in (gt.get("nets") or {}).values():
        if not isinstance(net, dict):
            continue
        for segment in (net.get("edges") or {}).values():
            if not isinstance(segment, (list, tuple)) or len(segment) < 2:
                continue
            first, second = _as_point(segment[0]), _as_point(segment[1])
            if first is None or second is None:
                continue
            wires.append([[first[0], height - first[1]],
                          [second[0], height - second[1]]])

    return {
        "coordinate_system": "image_top_left",
        "image_size": [int(width), int(height)],
        "components": components,
        "pins": pins,
        "wires": wires,
        "junctions": [],
        "logical_groups": [],
    }
