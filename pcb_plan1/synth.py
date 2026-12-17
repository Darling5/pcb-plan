"""Synthetic schematic fixtures used by the integration test and the demo runner.

These images are drawn from a registered template, so they validate plumbing,
coordinate conventions and schema compatibility only. They are NOT a recognition
benchmark and must never be quoted as an accuracy result.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

SYMBOL_SIZE = (40, 20)
GREEN = (0, 170, 0)
BLACK = (0, 0, 0)

SYMBOL_LIBRARY = {
    "schema": "symbol-library-v1",
    "symbols": [{
        "id": "resistor_h", "type": "resistor", "name": None,
        "image": "resistor.png", "bbox": [0, 0, 40, 20],
        "designator_prefix": "R", "rotations": [0],
        "pins": [
            {"number": "1", "name": "1", "point": [2, 10], "direction": [-1, 0]},
            {"number": "2", "name": "2", "point": [38, 10], "direction": [1, 0]},
        ],
    }],
}


def draw_symbol():
    """The single registered template: a hollow black rectangle with two side pins."""
    image = Image.new("RGB", SYMBOL_SIZE, (255, 255, 255))
    ImageDraw.Draw(image).rectangle([10, 4, 29, 15], outline=BLACK, width=2)
    return image


def _write_library(library_dir):
    library_dir.mkdir(parents=True, exist_ok=True)
    draw_symbol().save(library_dir / "resistor.png")
    (library_dir / "symbols.json").write_text(
        json.dumps(SYMBOL_LIBRARY, ensure_ascii=False, indent=2), encoding="utf-8")


def _config(library="library/symbols.json"):
    return {
        "schema": "plan1-config-v1",
        "detector": {"type": "template", "library": library,
                     "threshold": 0.85, "max_detections": 50},
        "ocr": {"backend": "none"},
        "wires": {"mode": "green", "min_length": 8},
        "topology": {"y_mode": "continuous", "box_y_mode": "continuous",
                     "snap": 1.0, "edge_policy": "input"},
    }


def build_fixture(directory):
    """Two symbols joined by a green wire, plus one pinless wire."""
    directory = Path(directory)
    _write_library(directory / "library")

    canvas = Image.new("RGB", (240, 120), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for x, y in ((20, 30), (150, 30)):
        canvas.paste(draw_symbol(), (x, y))
    draw.line([(58, 40), (152, 40)], fill=GREEN, width=3)     # joins both symbols
    draw.line([(30, 90), (210, 90)], fill=GREEN, width=3)     # no pins -> orphan wire

    image_path = directory / "sheet.png"
    canvas.save(image_path)
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(_config(), ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, config_path, _config()


def build_crossing_fixture(directory):
    """Two green wires crossing with NO junction dot: the crossing must stay open."""
    directory = Path(directory)
    _write_library(directory / "library")

    canvas = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    placements = ((10, 90), (150, 90), (98, 40), (98, 140))
    for x, y in placements:
        canvas.paste(draw_symbol(), (x, y))
    # Each wire endpoint is placed exactly on one symbol pin so attachment is unambiguous.
    draw.line([(48, 100), (152, 100)], fill=GREEN, width=3)   # horizontal trunk
    draw.line([(100, 50), (100, 150)], fill=GREEN, width=3)   # vertical trunk, no dot

    image_path = directory / "crossing.png"
    canvas.save(image_path)
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(_config(), ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, config_path, _config()
