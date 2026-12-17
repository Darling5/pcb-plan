"""Batch inference entry point used by the acceptance harness.

Interface contract (do not change without updating acceptance/):
    python infer_batch.py --manifest INPUTS.json --out OUTPUT_DIR [options]

The manifest handed to this program contains only ``id`` and ``image``.
Ground truth is never passed in and must never be read here.

This baseline is fully local: no network calls, no model downloads, and
therefore no token-usage log. An absent usage log is not evidence of zero
token consumption -- it means no metered call was made by this program.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pcb_plan1.io_utils import load_input_manifest, save_json, require
from pcb_plan1.ocr import make_ocr
from pcb_plan1.pipeline import (build_detector, draw_overlay, load_config, run_case,
                                summarize, write_output)
from pcb_plan1.vision import read_rgb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="JSON list of {id, image} only")
    parser.add_argument("--out", required=True, help="Output directory; created if missing")
    parser.add_argument("--config", help="Plan 1 JSON config; defaults to local-only settings")
    parser.add_argument("--usage-log", help="Accepted for interface compatibility; unused locally")
    parser.add_argument("--layout", choices=("flat", "nested"), default="flat",
                        help="flat=<out>/<id>.json, nested=<out>/<id>/<id>.json")
    parser.add_argument("--perception-dir", help="Optional dump of intermediate perception JSON")
    parser.add_argument("--overlay-dir", help="Optional annotated PNG dump for debugging")
    parser.add_argument("--summary", help="Optional path for the aggregate run report")
    args = parser.parse_args(argv)

    rows = load_input_manifest(args.manifest)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.config:
        config, config_dir = load_config(args.config)
    else:
        config, config_dir = {"schema": "plan1-config-v1", "detector": {"type": "none"},
                              "ocr": {"backend": "none"},
                              "wires": {"mode": "green"},
                              "topology": {"y_mode": "continuous",
                                           "box_y_mode": "continuous",
                                           "snap": 1.0, "edge_policy": "input"}}, Path.cwd()

    detector, detector_warnings = build_detector(config, config_dir)
    ocr = make_ocr(config.get("ocr", {}) or {}, config_dir)

    perception_dir = Path(args.perception_dir).resolve() if args.perception_dir else None
    overlay_dir = Path(args.overlay_dir).resolve() if args.overlay_dir else None
    if perception_dir:
        perception_dir.mkdir(parents=True, exist_ok=True)
    if overlay_dir:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    reports, failures = {}, []
    for row in rows:
        case_id, image = row["id"], Path(row["image"])
        if not image.is_file():
            failures.append({"id": case_id, "error": f"图片不存在: {image}"})
            print(f"[skip] {case_id}: 图片不存在 {image}", file=sys.stderr)
            continue
        try:
            official, perception, report = run_case(image, config, config_dir, detector, ocr)
        except (ValueError, OSError, RuntimeError) as error:
            failures.append({"id": case_id, "error": str(error)})
            print(f"[fail] {case_id}: {error}", file=sys.stderr)
            continue

        report["warnings"] = detector_warnings + report["warnings"]
        # Write each case immediately so a later crash or timeout keeps valid results.
        write_output(out, case_id, official, args.layout)
        if perception_dir:
            save_json(perception_dir / f"{case_id}.json", perception)
        if overlay_dir:
            draw_overlay(read_rgb(image), perception, overlay_dir / f"{case_id}.png")
        reports[case_id] = report
        print(f"[ok] {case_id} nets={report['counts']['nets']} "
              f"warn={len(report['warnings'])}", flush=True)

    summary = summarize(reports)
    summary["failures"] = failures
    summary["config"] = {"detector": config.get("detector", {}), "ocr": config.get("ocr", {}),
                         "wires": config.get("wires", {}), "topology": config.get("topology", {})}
    summary["external_model_calls"] = 0
    summary["usage_log_note"] = ("本基线为纯本地运行，未产生任何计费调用；"
                                 "缺少 usage 日志不等于零 token 消耗")
    if args.summary:
        save_json(args.summary, summary)

    require(rows, "推理清单为空")
    print(json.dumps({k: summary[k] for k in
                      ("cases", "warning_counts", "pin_attachment_counts")},
                     ensure_ascii=False, indent=2))
    if failures:
        print(f"{len(failures)} 个案例失败；已完成 {len(reports)}/{len(rows)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"推理失败: {error}", file=sys.stderr)
        raise SystemExit(2)
    except Exception:                       # pragma: no cover - defensive
        traceback.print_exc()
        raise SystemExit(3)
