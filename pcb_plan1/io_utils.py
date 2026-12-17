"""Strict JSON, atomic output and manifest validation shared by the inference CLI."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object,
                      parse_constant=_constant)


def save_json(path, value):
    """Atomic replace. The caller must decide whether an existing output may be replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_case_id(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None,
            f"Unsafe case id: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    require(value.upper() not in reserved and not value.startswith("_"), f"Reserved case id: {value}")
    return value


def load_input_manifest(path):
    """GT/labels are forbidden here; the evaluator passes only id and image."""
    path = Path(path).resolve()
    data = load_json(path)
    require(isinstance(data, list) and data, "Input manifest must be a non-empty list")
    output, seen = [], set()
    for row in data:
        require(isinstance(row, dict), "Each manifest row must be an object")
        require(set(row) <= {"id", "image"}, "Inference manifest accepts only id/image; GT is not permitted")
        cid = validate_case_id(row.get("id"))
        require(cid.casefold() not in seen, f"Case-insensitive duplicate case id: {cid}")
        seen.add(cid.casefold())
        require(isinstance(row.get("image"), str) and row["image"], f"Missing image: {cid}")
        image_path = (path.parent / row["image"]).resolve()
        # Existence is checked per case, so one bad image cannot suppress other cases.
        output.append({"id": cid, "image": str(image_path)})
    return output
