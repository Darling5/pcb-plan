"""Offline-first OCR adapters. No Qwen calls and no implicit model downloads."""
from __future__ import annotations

from pathlib import Path
import importlib.util
import math
import re
import hashlib

import cv2
import numpy as np

from .io_utils import load_json, require


class NullOCR:
    def __call__(self, rgb):
        return []


class RapidOCRAdapter:
    # Config keys are lowercase (det/rec/cls); rapidocr's own parameters are capitalised.
    _MODEL_FILES = {
        "det": "PP-OCRv6_det_small.onnx",
        "rec": "PP-OCRv6_rec_small.onnx",
        "cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    }

    def __init__(self, config, config_dir="."):
        from rapidocr import RapidOCR
        bundled = Path(importlib.util.find_spec("rapidocr").origin).parent / "models"
        # Resolution order for each model file:
        #   1. the configured path, relative to the config file
        #   2. the same basename shipped inside the rapidocr wheel
        #   3. hard error -- a runtime download is never attempted, so a typo in
        #      the config cannot silently select a different model.
        models = config.get("models", {}) or {}
        resolved = {}
        for key, filename in self._MODEL_FILES.items():
            configured = models.get(key)
            if configured:
                candidates = [Path(config_dir) / configured, bundled / Path(configured).name]
            else:
                candidates = [bundled / filename]
            for candidate in candidates:
                if candidate.is_file():
                    resolved[key] = candidate.resolve()
                    break
            require(key in resolved,
                    f"缺少离线 OCR {key} 模型（已尝试 {config_dir} 与 rapidocr 内置模型）；"
                    f"请在 ocr.models.{key} 指定存在的路径。不会自动下载。")
        params = {f"{key.capitalize()}.model_path": str(path) for key, path in resolved.items()}
        params.update({"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                       "EngineConfig.onnxruntime.inter_op_num_threads": 1})
        params.update(config.get("params", {}))
        self.engine = RapidOCR(params=params)
        self.min_score = float(config.get("min_score", 0.45))
        self.tile_designators = bool(config.get("tile_designators", False))
        self.collect_named_power_rotations = bool(config.get("collect_named_power_rotations", False))
        self.named_power_rotation_evidence = None

    def _read(self, rgb):
        result = self.engine(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
        texts = getattr(result, "txts", None)
        boxes = getattr(result, "boxes", None)
        scores = getattr(result, "scores", None)
        if texts is None or boxes is None:
            return []
        output = []
        for index, (text, points) in enumerate(zip(texts, boxes)):
            score = float(scores[index]) if scores is not None else 0.0
            if score < self.min_score:
                continue
            points = np.asarray(points, dtype=float)
            output.append({"text": str(text), "score": score,
                           "bbox": [float(points[:, 0].min()), float(points[:, 1].min()),
                                    float(points[:, 0].max() + 1), float(points[:, 1].max() + 1)]})
        return output

    def recognize_symbol_views(self, views):
        """Bounded direct recognition of caller-owned, already isolated views."""
        require(len(views) <= 320, "Symbol recognition exceeds 320-view budget")
        if not views:
            return []
        result = self.engine.recognize_txt([cv2.cvtColor(view, cv2.COLOR_RGB2BGR) for view in views])
        require(result.txts is not None and result.scores is not None and
                len(result.txts) == len(result.scores) == len(views), "Symbol recognition length mismatch")
        return [{"text": str(word), "score": float(score)}
                for word, score in zip(result.txts, result.scores)]

    def read_box_labels(self, rgb, bbox, padding=32, remove_colour=False):
        """Read a detected box at higher resolution, preserving original pixel coordinates."""
        height, width = rgb.shape[:2]
        x1, y1 = max(0, math.floor(bbox[0] - padding)), max(0, math.floor(bbox[1] - padding))
        x2, y2 = min(width, math.ceil(bbox[2] + padding)), min(height, math.ceil(bbox[3] + padding))
        if x2 <= x1 or y2 <= y1:
            return []
        scale = min(2.0, 1600.0 / max(x2 - x1, y2 - y1))
        if scale < 1.0:
            return []
        patch = rgb[y1:y2, x1:x2]
        if remove_colour:
            patch = patch.copy()
            pixels = patch.astype(np.int16)
            patch[pixels.max(axis=2) - pixels.min(axis=2) > 25] = 255
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sx, sy = patch.shape[1] / (x2 - x1), patch.shape[0] / (y2 - y1)
        output = []
        for text in self._read(patch):
            a, b, c, d = text["bbox"]
            output.append({**text, "bbox": [a / sx + x1, b / sy + y1, c / sx + x1, d / sy + y1],
                           "source": "black_box_crop" if remove_colour else "box_crop"})
        return output

    def read_box_black_label_views(self, rgb, bbox, padding=32):
        from .ic_ocr_review import gray_reviews
        first = self.read_box_labels(rgb, bbox, padding=padding)
        return {"first": first, "second": gray_reviews(self, rgb, first, remove_colour=True)}

    def read_box_gray_label_views(self, rgb, bbox, padding=32):
        """Confirm expanded crop words without assuming colored label ink."""
        from .ic_ocr_review import gray_reviews
        first = self.read_box_labels(rgb, bbox, padding=padding)
        return {"first": first, "second": gray_reviews(self, rgb, first)}

    def read_box_black_detect_views(self, rgb, bbox, padding=32):
        from .ic_ocr_review import gray_reviews
        first = self.read_box_labels(rgb, bbox, padding=padding, remove_colour=True)
        return {"first": first, "second": gray_reviews(self, rgb, first, remove_colour=True)}

    def read_box_label_views(self, rgb, bbox, padding=32):
        """Two bounded OCR views for supplemental pins, never direct text replacement."""
        from .ic_ocr_review import merge_texts, soft_crop, tile_starts
        height, width = rgb.shape[:2]
        x1, y1 = max(0, math.floor(bbox[0] - padding)), max(0, math.floor(bbox[1] - padding))
        x2, y2 = min(width, math.ceil(bbox[2] + padding)), min(height, math.ceil(bbox[3] + padding))
        if x2 <= x1 or y2 <= y1:
            return {"first": [], "second": [], "tiles": 0, "reviewed_texts": 0}
        xs, ys = tile_starts(x1, x2), tile_starts(y1, y2)
        require(len(xs) * len(ys) <= 9, "IC review exceeds nine-tile budget")
        texts = []
        for y in ys:
            for x in xs:
                bounds = [x, y, min(x2, x + 650), min(y2, y + 650)]
                local = self.read_box_labels(rgb, bounds, padding=0)
                texts.extend(t for t in local if not (
                    (x > x1 and t["bbox"][0] < x + 4) or
                    (y > y1 and t["bbox"][1] < y + 4) or
                    (bounds[2] < x2 and t["bbox"][2] > bounds[2] - 4) or
                    (bounds[3] < y2 and t["bbox"][3] > bounds[3] - 4)))
        first = merge_texts(texts)
        second = []
        jobs = []
        for index, text in enumerate(first):
            if len(jobs) >= 512:
                break
            crop = soft_crop(rgb, text["bbox"])
            if crop is not None:
                jobs.append((index, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)))
        if jobs:
            result = self.engine.recognize_txt([crop for _, crop in jobs])
            require(result.txts is not None and result.scores is not None and
                    len(result.txts) == len(jobs) == len(result.scores),
                    "IC recognizer output length differs from input")
            for (index, _), token, score in zip(jobs, result.txts, result.scores):
                score = float(score)
                if score >= .9:
                    second.append({**first[index], "text": str(token), "score": score,
                                   "source": "soft_recognition"})
        return {"first": first, "second": second, "tiles": len(xs) * len(ys),
                "reviewed_texts": len(jobs)}

    def __call__(self, rgb):
        rgb = np.asarray(rgb)
        self.named_power_rotation_evidence = None
        output = self._read(rgb)
        height, width = rgb.shape[:2]
        if not self.tile_designators:
            return output
        from .power import classify_power_label
        from .segment import EMITTABLE_TYPES, classify_designator

        if width > 1500:
            tile_w, tile_h = 700, 550
            xs = sorted(set(range(0, max(1, width - tile_w + 1), tile_w - 120)) |
                        {max(0, width - tile_w)})
            ys = sorted(set(range(0, max(1, height - tile_h + 1), tile_h - 100)) |
                        {max(0, height - tile_h)})
            for y in ys:
                for x in xs:
                    for candidate in self._read(rgb[y:y + tile_h, x:x + tile_w]):
                        token = candidate["text"].strip().upper()
                        if (candidate["score"] < 0.9 or
                                (classify_designator(token) not in EMITTABLE_TYPES and
                                 classify_power_label(token) != "v")):
                            continue
                        box = candidate["bbox"]
                        if ((x and box[0] < 4) or (y and box[1] < 4) or
                                (x + tile_w < width and box[2] > tile_w - 4) or
                                (y + tile_h < height and box[3] > tile_h - 4)):
                            continue
                        box = [box[0] + x, box[1] + y, box[2] + x, box[3] + y]
                        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        if any(existing["text"].strip().upper() == token and
                               abs((existing["bbox"][0] + existing["bbox"][2]) / 2 - cx) < 20 and
                               abs((existing["bbox"][1] + existing["bbox"][3]) / 2 - cy) < 20
                               for existing in output):
                            continue
                        output.append({**candidate, "bbox": box, "source": "tile"})

        if getattr(self, "collect_named_power_rotations", False):
            self.named_power_rotation_evidence = {
                "image_sha256": hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
                "image_shape": list(rgb.shape), "native_min_score": self.min_score, "views": {"1": [], "3": []}}
        for rotation in (1, 3):
            for candidate in self._read(np.rot90(rgb, rotation)):
                token = candidate["text"].strip().upper()
                if self.named_power_rotation_evidence is not None and token in {"VCC", "VDD"}:
                    x1, y1, x2, y2 = candidate["bbox"]
                    mapped = ([width - y2, x1, width - y1, x2] if rotation == 1
                              else [y1, height - x2, y2, height - x1])
                    self.named_power_rotation_evidence["views"][str(rotation)].append(
                        {"text": token, "raw_text": candidate["text"], "score": candidate["score"], "bbox": mapped})
                if (candidate["score"] < 0.9 or
                        not re.fullmatch(r"[+-]?\d+(?:\.\d+)?V", token)):
                    continue
                x1, y1, x2, y2 = candidate["bbox"]
                box = ([width - y2, x1, width - y1, x2] if rotation == 1
                       else [y1, height - x2, y2, height - x1])
                if box[3] - box[1] < 1.2 * (box[2] - box[0]):
                    continue
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                if any(existing["text"].strip().upper() == token and
                       abs((existing["bbox"][0] + existing["bbox"][2]) / 2 - cx) < 20 and
                       abs((existing["bbox"][1] + existing["bbox"][3]) / 2 - cy) < 20
                       for existing in output):
                    continue
                output.append({**candidate, "bbox": box, "source": "rotated"})
        return output


class GlyphOCR:
    """Tiny registered-font OCR for synthetic fixtures; NOT a real schematic OCR model."""
    def __init__(self, font_bank):
        raw = load_json(font_bank)
        require(raw.get("purpose") == "synthetic_registered_font", "Glyph bank must be marked synthetic")
        self.glyphs = {char: np.asarray(mask, dtype=np.uint8) for char, mask in raw["glyphs"].items()}

    def __call__(self, rgb):
        values = np.asarray(rgb).astype(np.int16)
        # Exclude colored pins/wires; this backend only knows the sample's black font.
        black = ((values.max(axis=2) - values.min(axis=2) < 25) & (values.max(axis=2) < 110)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(black, 8)
        glyphs = []
        for index in range(1, count):
            x, y, w, h, area = map(int, stats[index])
            if h < 5 or h > 35 or w > 35 or area < 4:
                continue
            patch = (labels[y:y + h, x:x + w] == index).astype(np.uint8)
            best_char, best_score = None, -1.0
            for char, reference in self.glyphs.items():
                if abs(reference.shape[0] - h) > 1 or abs(reference.shape[1] - w) > 1:
                    continue
                candidate = cv2.resize(patch, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_NEAREST)
                denominator = np.logical_or(candidate, reference).sum()
                score = float(np.logical_and(candidate, reference).sum() / max(1, denominator))
                if score > best_score:
                    best_char, best_score = char, score
            if best_char is not None and best_score >= 0.86:
                glyphs.append({"char": best_char, "bbox": [x, y, x + w, y + h], "score": best_score})
        rows = []
        for glyph in sorted(glyphs, key=lambda v: (v["bbox"][1], v["bbox"][0])):
            center_y = (glyph["bbox"][1] + glyph["bbox"][3]) / 2
            row = next((r for r in rows if abs(r["center_y"] - center_y) < 5), None)
            if row is None:
                row = {"center_y": center_y, "items": []}
                rows.append(row)
            row["items"].append(glyph)
        output = []
        for row in rows:
            words, word = [], []
            for glyph in sorted(row["items"], key=lambda v: v["bbox"][0]):
                if word and glyph["bbox"][0] - word[-1]["bbox"][2] > 12:
                    words.append(word)
                    word = []
                word.append(glyph)
            if word:
                words.append(word)
            for word in words:
                output.append({"text": "".join(g["char"] for g in word),
                               "score": min(g["score"] for g in word),
                               "bbox": [min(g["bbox"][0] for g in word), min(g["bbox"][1] for g in word),
                                        max(g["bbox"][2] for g in word), max(g["bbox"][3] for g in word)]})
        return output


def make_ocr(config, config_dir):
    backend = config.get("backend", "rapidocr")
    if backend == "none":
        return NullOCR()
    if backend == "glyph_demo":
        return GlyphOCR((Path(config_dir) / config["font_bank"]).resolve())
    require(backend == "rapidocr", f"Unsupported OCR backend: {backend}")
    return RapidOCRAdapter(config, config_dir)


def bind_component_text(detections, texts, max_distance=140.0):
    """Global one-to-one text assignment, no free rewriting/case normalization."""
    from scipy.optimize import linear_sum_assignment
    if not detections:
        return [], [{"type": "no_components_detected"}]
    warnings, output = [], []
    for detection in detections:
        item = dict(detection)
        item["designator"] = None
        item["name"] = detection.get("name")
        item["value"] = None
        output.append(item)

    used = set()
    def costs_for(rows, candidates, attribute):
        costs = np.full((len(rows), len(candidates) + len(rows)), 1e6, dtype=float)
        costs[:, len(candidates):] = max_distance + 1
        for r, item_index in enumerate(rows):
            item = output[item_index]
            box = item["bbox"]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            for c, text_index in enumerate(candidates):
                text = texts[text_index]
                value = text["text"].strip()
                if attribute == "designator":
                    prefix = re.escape(item.get("designator_prefix", ""))
                    if not re.fullmatch(prefix + r"[0-9]+(?:[A-Za-z])?", value):
                        continue
                elif item["type"] in ("resistor", "capacitor") and not re.search(r"[0-9]", value):
                    continue
                tbox = text["bbox"]
                tx, ty = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
                # Box-to-text distance, with a mild horizontal penalty, not sequential numbering.
                dx = max(box[0] - tx, 0, tx - box[2])
                dy = max(box[1] - ty, 0, ty - box[3])
                distance = math.hypot(dx, dy) + 0.15 * abs(tx - cx)
                if distance <= max_distance:
                    costs[r, c] = distance + 5 * (1 - text["score"])
        return costs

    candidates = [i for i, text in enumerate(texts) if re.fullmatch(r"[A-Za-z]+[0-9]+[A-Za-z]?", text["text"].strip())]
    rows = list(range(len(output)))
    matrix = costs_for(rows, candidates, "designator")
    for r, c in zip(*linear_sum_assignment(matrix)):
        if c < len(candidates) and matrix[r, c] <= max_distance:
            index = candidates[c]
            output[rows[r]]["designator"] = texts[index]["text"].strip()
            used.add(index)

    candidates = [i for i in range(len(texts)) if i not in used]
    rows = [i for i, item in enumerate(output) if item["type"] in ("resistor", "capacitor", "ic")]
    if rows:
        matrix = costs_for(rows, candidates, "attribute")
        for r, c in zip(*linear_sum_assignment(matrix)):
            if c < len(candidates) and matrix[r, c] <= max_distance:
                item = output[rows[r]]
                field = "name" if item["type"] == "ic" else "value"
                # Keep original characters and whitespace for strict scoring.
                item[field] = texts[candidates[c]]["text"]
    occurrences = {}
    for index, item in enumerate(output):
        value = item["designator"]
        if value is None:
            item["designator"] = f"UNRESOLVED_{index + 1:04d}"
            warnings.append({"type": "missing_designator", "object_index": index,
                             "fallback": item["designator"]})
        else:
            occurrences.setdefault(value, []).append(index)
    for value, indices in occurrences.items():
        if len(indices) > 1:
            # Explicitly NOT claiming the official source-ID-based duplicate ordering.
            for n, index in enumerate(indices, 1):
                output[index]["designator"] = f"{value}__UNRESOLVED_{n}"
            warnings.append({"type": "duplicate_designator_unresolved", "text": value,
                             "note": "Official duplicate numbering cannot be inferred from reading order"})
    return output, warnings
