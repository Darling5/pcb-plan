"""Exclude observed one-sided connector frame walls from wire connectivity."""
import math

import numpy as np

from .frame_body_inventory import observe_frame_bodies
from .power import _red_mask
from .short_wire_review import colour_support, raw_colour_connected
from .topology import project


def exclude_connector_frame_walls(perception, rgb):
    if rgb.shape[0] * rgb.shape[1] > 16_000_000:
        return perception, []
    walls = []
    for body in observe_frame_bodies(rgb)["bodies"]:
        banks = body["banks"]
        if body["ink_family"] != "red" or len(banks) != 1:
            continue
        bank = banks[0]
        if not bank["regular"] or len(bank["slots"]) < 8:
            continue
        a, b, c, d = body["bbox"]
        side = bank["side"]
        if side in ("left", "right"):
            axis, fixed, lower, upper = 1, a if side == "left" else c, b, d
        else:
            axis, fixed, lower, upper = 0, b if side == "top" else d, a, c
        walls.append((axis, fixed, lower, upper))
    if not walls:
        return perception, []

    red = _red_mask(rgb)
    r, g, b = np.moveaxis(rgb.astype(np.int16), 2, 0)
    green = (g > r + 25) & (g > b + 25)
    blank = np.zeros_like(red)
    pins = [[p["point"]["x"], p["point"]["y"]]
            for group in perception.get("pins", {}).values() for p in group.values()]
    result = dict(perception)
    removed = []
    for key in ("wires", "connectors"):
        kept = []
        for line in perception.get(key, []):
            along_wall = any(
                all(abs(p[1-axis] - fixed) <= 1.25 and lower <= p[axis] <= upper for p in line)
                and abs(line[0][1-axis] - line[1][1-axis]) <= 1
                for axis, fixed, lower, upper in walls)
            if along_wall and math.dist(*line) >= 10 and not any(project(p, line)[0] <= 2 for p in pins):
                support = colour_support(red, green, line)
                if (not support["out_of_bounds"] and support["red_support"] >= .98
                        and support["green_support"] == 0 and raw_colour_connected(red, blank, line)):
                    removed.append({"kind": key, "segment": line})
                    continue
            kept.append(line)
        result[key] = kept
    return (result, removed) if removed else (perception, [])
