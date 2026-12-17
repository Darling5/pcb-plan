#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""edarace_bridge.py —— 把方案一的输出接进 edarace 的内部结构。

为什么需要这一层
----------------
两边用的**不是同一套中间表示**，而且**故意不是**：

| 层 | 结构 | 谁负责 |
|---|---|---|
| 官方提交格式 | `nets[nid] = {"hyperGraph": "(U1.2,R1.1)", "edges": {"edge_1": [{"x":..},{"x":..}]}}` | 最终产物 |
| **edarace 内部结构** | `nets[nid] = {"pins": ["U1.2", "R1.1"], "lines": [((x,y),(x,y)), ...]}` | 管线与量具之间的公共语 |
| 方案一 `build_graph` 输出 | 官方提交格式 | 本工程 |

edarace 的 `compat.build_output()` 负责「内部结构 → 官方格式」（同时写多种布局、
`Name`/`name` 双写、type 救回）。

**所以方案一必须产出内部结构，不能直接把官方格式丢过去。**
否则等于绕过 compat 层，把「布局 / 字段别名 / type 救回」这些已经解决的问题重新引入一遍。

关键性质：这一层是**纯结构映射，零坐标运算**。
`build_graph()` 内部已经做完了 y 翻转（`out_point` / 盒输出），
所以这里绝不能再碰坐标 —— 碰了就是第二次翻转，比不翻更糟。

与 edarace 的关系
-----------------
本模块**不 import edarace**。理由：PCB_Plan 的测试套件必须能在没有 edarace 的机器上跑。
耦合方向只有一条：edarace 的 `pipeline_plan1.py` 把 PCB_Plan 的根目录加进 `sys.path`
再 import 本模块。

契约细节（逐条对照 `compat.build_output`，不能猜）
--------------------------------------------------
- `components[cid]["bbox"]` → `list(c.get("bbox") or [0,0,0,0])`，必须是四元列表。
- `pins[cid][n]` 的 **n 不带 `pin_` 前缀** —— `build_output` 会自己调 `pin_key()` 加回去。
- `pins[cid][n]["point"]` → `tuple(v["point"])`，必须是可迭代的二元组。
- `nets[nid]["pins"]` → `"(...)"` 由 `",".join(refs)` 拼出，所以这里给**列表**。
- `nets[nid]["lines"]` → 每个元素解包成 `(p1, p2)`，每点再 `tuple()`，所以给**点对列表**。
- `warnings` 声明为 `List[str]`（见 `decision_log.add_case`），所以要转成字符串，
  不能把方案一的告警字典原样透传。
"""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

#: 内部结构的四个顶层键。少了任何一个，`build_output` 都会静默产出空段。
DOC_KEYS = ("components", "pins", "nets", "warnings")

#: 管线名，会出现在 edarace 的 run.log 与 decision_log 里。
PIPELINE_NAME = "plan1"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _as_point(value: Any) -> Optional[Tuple[float, float]]:
    """点归一化。认 `{x,y}` / `[x,y]` / `(x,y)`；认不出返回 None。"""
    if isinstance(value, dict):
        x, y = value.get("x"), value.get("y")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    else:
        return None
    if isinstance(x, bool) or isinstance(y, bool):
        return None
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    return float(x), float(y)


def _finite_box(value: Any) -> Optional[List[float]]:
    if isinstance(value, dict):
        value = [value.get(k) for k in ("x1", "y1", "x2", "y2")]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        out.append(float(v))
    return out


def _pick(mapping: Dict[str, Any], names: Sequence[str]) -> Any:
    """大小写不敏感地取字段。`Name` / `name` / `NAME` 都要认。"""
    if not isinstance(mapping, dict):
        return None
    for n in names:
        if n in mapping:
            return mapping[n]
    lowered = {k.lower(): v for k, v in mapping.items() if isinstance(k, str)}
    for n in names:
        if n.lower() in lowered:
            return lowered[n.lower()]
    return None


def strip_pin_prefix(key: Any) -> str:
    """`pin_7` -> `7`。`build_output` 会自己把前缀加回去。"""
    text = str(key)
    return text[4:] if text.startswith("pin_") else text


def split_ref(ref: str, known_ids: Optional[Iterable[str]] = None
              ) -> Optional[Tuple[str, str]]:
    """`"U1.7"` -> `("U1", "7")`。

    元件 id 可能自己含点（官方 GT 里有 `∅200.198` 这种），
    所以**不能**用 `rpartition('.')` 硬切 —— 要先按最长前缀匹配已知 id。
    """
    if not isinstance(ref, str) or "." not in ref:
        return None
    if known_ids:
        for cid in sorted(known_ids, key=len, reverse=True):
            if ref.startswith(cid + ".") and len(ref) > len(cid) + 1:
                return cid, ref[len(cid) + 1:]
    cid, _, number = ref.rpartition(".")
    return (cid, number) if cid and number else None


def parse_hypergraph(text: Any, known_ids: Optional[Iterable[str]] = None
                     ) -> List[str]:
    """把 `hyperGraph` 解析成 ref 列表。认字符串与列表两种写法。

    无法解析成 `cid.num` 的条目**保留**（不丢），只是记一条告警 ——
    丢掉会让超图悄悄变短，而悬空引用应该由量具的 C5-13 去报。
    """
    if isinstance(text, (list, tuple)):
        items = [str(x) for x in text]
    elif isinstance(text, str):
        s = text.strip()
        if s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
        items = [x.strip() for x in s.split(",")] if s.strip() else []
    else:
        return []
    return [x for x in items if x]


def edges_to_lines(edges: Any) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """`edges` 拍平成点对列表。认 dict / list，段内认双点列表也认 start/end。"""
    if isinstance(edges, dict):
        segments = list(edges.values())
    elif isinstance(edges, (list, tuple)):
        segments = list(edges)
    else:
        return []

    lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for seg in segments:
        if isinstance(seg, dict):
            if "start" in seg or "end" in seg:
                seg = [seg.get("start"), seg.get("end")]
            else:
                # 有些写法是 {"p1":.., "p2":..} 或 {"a":.., "b":..}
                vals = list(seg.values())
                if len(vals) == 2:
                    seg = vals
        if not isinstance(seg, (list, tuple)) or len(seg) < 2:
            continue
        p1, p2 = _as_point(seg[0]), _as_point(seg[1])
        if p1 is None or p2 is None:
            continue
        lines.append((p1, p2))
    return lines


def _stringify_warnings(items: Any) -> List[str]:
    """把方案一的告警（多为字典）压成字符串。

    `decision_log.add_case` 的签名声明 `warnings: List[str]`。
    透传字典虽然能序列化，但会让日志里出现两种形状，读的人得先判断类型。
    """
    out: List[str] = []
    for item in items or []:
        if isinstance(item, str):
            out.append(item)
            continue
        if isinstance(item, dict):
            kind = item.get("type") or item.get("kind") or "warning"
            rest = {k: v for k, v in item.items() if k not in ("type", "kind")}
            out.append(f"{kind}: {rest}" if rest else str(kind))
            continue
        out.append(str(item))
    return out


# ---------------------------------------------------------------------------
# 核心：官方格式 -> edarace 内部结构
# ---------------------------------------------------------------------------

def to_internal(official: Dict[str, Any],
                warnings: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """方案一的 `build_graph` 输出 -> edarace 内部结构。

    **纯结构映射，不做任何坐标运算。** 见模块 docstring 的说明。

    宽容策略与 `compat.read_document` 对齐：单条坏数据记告警并跳过，
    绝不因为一条坏数据丢掉整例（丢整例是静默 0 分）。
    """
    issues: List[Any] = list(warnings or [])
    doc: Dict[str, Any] = {"components": {}, "pins": {}, "nets": {}, "warnings": []}

    if not isinstance(official, dict):
        doc["warnings"] = _stringify_warnings(issues + ["顶层不是 object"])
        return doc

    # ---- components ----
    comps_raw = official.get("components") or {}
    if not isinstance(comps_raw, dict):
        issues.append("components 不是 object，已忽略")
        comps_raw = {}
    for cid, comp in comps_raw.items():
        cid = str(cid)
        if not isinstance(comp, dict):
            issues.append(f"{cid}: component 不是 object，已跳过")
            continue
        bbox = _finite_box(comp.get("bbox"))
        if bbox is None:
            issues.append(f"{cid}: bbox 非法（需要四个有限数），已丢弃该元件")
            continue
        name = _pick(comp, ("name", "Name", "NAME"))
        if name is None and comp.get("type") not in {"box", "ic"}:
            name = cid
        doc["components"][cid] = {
            "type": comp.get("type"),
            "name": name,
            "value": _pick(comp, ("value", "Value")),
            "bbox": bbox,
        }

    # ---- pins ----
    pins_raw = official.get("pins") or {}
    if not isinstance(pins_raw, dict):
        issues.append("pins 不是 object，已忽略")
        pins_raw = {}
    for cid, group in pins_raw.items():
        cid = str(cid)
        if cid not in doc["components"]:
            # 悬空引用：保留会污染结构，丢掉会让引脚静默消失。这里选择丢掉 + 告警，
            # 因为 build_output 只写 components/pins/nets，孤立 pins 段必然写不出去。
            issues.append(f"pins 引用了不存在的元件 {cid}，已跳过该组")
            continue
        if not isinstance(group, dict):
            issues.append(f"{cid}: pins 不是 object，已跳过")
            continue
        slot: Dict[str, Any] = {}
        for key, pin in group.items():
            if not isinstance(pin, dict):
                issues.append(f"{cid}.{key}: pin 不是 object，已跳过")
                continue
            point = _as_point(_pick(pin, ("point", "Point")))
            if point is None:
                issues.append(f"{cid}.{key}: point 非法，已跳过")
                continue
            slot[strip_pin_prefix(key)] = {
                "pinname": str(_pick(pin, ("pinname", "name", "Name")) or ""),
                "point": point,
            }
        if slot:
            doc["pins"][cid] = slot

    # ---- nets ----
    known = set(doc["components"])
    nets_raw = official.get("nets") or {}
    if not isinstance(nets_raw, dict):
        issues.append("nets 不是 object，已忽略")
        nets_raw = {}
    for nid, net in nets_raw.items():
        nid = str(nid)
        if not isinstance(net, dict):
            issues.append(f"{nid}: net 不是 object，已跳过")
            continue
        text = _pick(net, ("hyperGraph", "hypergraph", "pins", "nodes"))
        refs = parse_hypergraph(text, known)
        for ref in refs:
            if split_ref(ref, known) is None:
                issues.append(f"{nid}: 引用 {ref!r} 不是合法的 `元件.引脚`，已原样保留")
        doc["nets"][nid] = {"pins": refs, "lines": edges_to_lines(net.get("edges"))}

    doc["warnings"] = _stringify_warnings(issues)
    return doc


# ---------------------------------------------------------------------------
# edarace Pipeline 实现
# ---------------------------------------------------------------------------

#: 兜底配置：一个**真能跑**的配置。
#: 注意 `configs/default.json` 的 `detector.library` 指向 `../symbols/symbols.json`，
#: 而工程里**没有 `symbols/` 目录** —— 直接拿它跑会在 prepare 阶段就抛异常。
#:
#: ⚠️ 这里的两处 `topology` 值**必须与 `configs/*.json` 一致**。
#: 2026-10-02 这里曾残留 `snap: 1.0`：JSON 配置扫到 15.0，兜底却还是 1.0。
#: 触发条件是「配置文件找不到」——提交镜像里少拷一个 `configs/` 就会命中，
#: 表现是分数从 94.35 静默掉到 74.95，不报任何错。已由
#: `tests/test_configs.py::test_fallback_config_agrees_with_the_json_configs` 锁死。
FALLBACK_CONFIG: Dict[str, Any] = {
    "schema": "plan1-config-v1",
    "detector": {"type": "none"},
    "ocr": {"backend": "none"},
    "wires": {"mode": "green", "min_length": 8, "dot_quadrant_min": 8},
    "topology": {"y_mode": "continuous", "box_y_mode": "continuous",
                 "snap": 15.0, "edge_policy": "input"},
}


def resolve_config_path(explicit: Optional[str] = None) -> Optional[Path]:
    """找一份可用的配置。顺序：显式参数 -> `PLAN1_CONFIG` -> `configs/bridge.json`。"""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("PLAN1_CONFIG")
    if env:
        candidates.append(Path(env))
    candidates.append(PROJECT_ROOT / "configs" / "bridge.json")
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


class PlanOnePipeline:
    """方案一（精细视觉 + 引脚优先拓扑恢复）的 edarace 管线适配。

    契约（见 `submission/edarace/pipeline.py`）::

        class Pipeline:
            name: str
            def prepare(self) -> None
            def predict(self, image_path: str) -> Dict
            def close(self) -> None

    `predict` 返回的必须是**内部结构**，不是官方格式。
    """

    name = PIPELINE_NAME
    uses_llm = False

    def __init__(self, config_path: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None,
                 **options: Any) -> None:
        self.options = dict(options)
        self.config_path = resolve_config_path(config_path)
        self._config_override = config
        self.config: Dict[str, Any] = {}
        self.config_dir: Path = PROJECT_ROOT
        self.detector: Any = None
        self.ocr: Any = None
        self.prepare_warnings: List[Any] = []
        self._ready = False
        self.vendor_pin_tables = []
        self.vendor_pin_review_enabled = False

    # ---------------------------------------------------------------- 生命周期
    def prepare(self) -> None:
        from .pipeline import build_detector, load_config

        if self._config_override is not None:
            self.config = dict(self._config_override)
            self.config_dir = PROJECT_ROOT
        elif self.config_path is not None:
            self.config, self.config_dir = load_config(self.config_path)
        else:
            self.config = dict(FALLBACK_CONFIG)
            self.config_dir = PROJECT_ROOT
            self.prepare_warnings.append(
                "未找到配置（PLAN1_CONFIG / configs/bridge.json），使用内置兜底配置")

        settings = (self.config.get('pin_recovery', {}) or {}).get('vendor_pin_review', {})
        if not isinstance(settings, dict) or type(settings.get('enabled',False)) is not bool:
            raise ValueError('Vendor pin review requires boolean opt-in')
        self.vendor_pin_review_enabled = settings.get('enabled',False)
        red_review=settings.get('red_measured_words',False)
        if type(red_review) is not bool:
            raise ValueError('Red word review requires boolean opt-in')
        self.uses_llm = self.vendor_pin_review_enabled
        if self.vendor_pin_review_enabled:
            tables = settings.get('tables',[])
            if (not isinstance(tables,list) or not 1 <= len(tables) <= 8
                    or any(not isinstance(t,dict) for t in tables)
                    or len(json.dumps(tables).encode()) > 65536
                    or not ((self.config.get('pin_recovery',{}) or {}).get('achromatic_ic_local_fields') is True
                        or red_review and (self.config.get('pin_recovery',{}) or {}).get('measured_word_rows') is True
                        and (self.config.get('model_recovery',{}) or {}).get('owned_word_consensus') is True)):
                raise ValueError('Vendor pin review requires bounded tables and local field review')
            self.vendor_pin_tables = tables

        try:
            self.detector, det_warnings = build_detector(self.config, self.config_dir)
            self.prepare_warnings.extend(det_warnings)
        except Exception as exc:                      # noqa: BLE001
            # 检测器建不起来不该让整批走兜底 —— 没器件只是没器件，导线与拓扑照跑。
            self.detector = None
            self.prepare_warnings.append(
                f"检测器初始化失败，本次不产出器件：{type(exc).__name__}: {exc}")

        try:
            from .ocr import make_ocr
            self.ocr = make_ocr(self.config.get("ocr", {}) or {}, self.config_dir)
        except Exception as exc:                      # noqa: BLE001
            self.ocr = None
            self.prepare_warnings.append(
                f"OCR 初始化失败，本次不识别位号：{type(exc).__name__}: {exc}")

        self._ready = True

    def predict(self, image_path: str) -> Dict[str, Any]:
        if not self._ready:
            self.prepare()
        from .pipeline import run_case

        reviewer = None
        arguments = {}
        if self.vendor_pin_review_enabled:
            from .pin_name_runtime import make_pin_name_reviewer
            reviewer = self.options.get('pin_name_reviewer') or make_pin_name_reviewer()
            arguments['pin_name_review'] = dict(vendor_tables=self.vendor_pin_tables,adjudicate=reviewer)
        try:
            official, perception, report = run_case(
                image_path, self.config, self.config_dir, self.detector, self.ocr, **arguments)
        except Exception as exc:
            # Calls already made must remain visible if later geometry fails.
            if reviewer is None or not reviewer.usage()['api_calls']:
                raise
            usage = reviewer.usage()
            return dict(components={},pins={},nets={},warnings=[
                'post_review_pipeline_failed: '+type(exc).__name__],
                token_usage=usage,llm_calls=usage['api_calls'])
        doc = to_internal(official, warnings=report.get("warnings"))
        doc["warnings"] = _stringify_warnings(self.prepare_warnings) + doc["warnings"]
        # 诊断用：保留管线自报的计数，便于在 run.log 里定位"哪一步是空的"。
        doc["counts"] = dict(report.get("counts") or {})
        if reviewer is not None:
            doc['token_usage'] = reviewer.usage()
            doc['llm_calls'] = doc['token_usage']['api_calls']
        return doc

    def close(self) -> None:
        self.detector = None
        self.ocr = None
        self._ready = False


def build_pipeline(**options: Any) -> PlanOnePipeline:
    """给 edarace 的 `build_pipeline()` 用的工厂。"""
    return PlanOnePipeline(**options)


__all__ = [
    "DOC_KEYS", "PIPELINE_NAME", "FALLBACK_CONFIG", "PlanOnePipeline",
    "build_pipeline", "edges_to_lines", "parse_hypergraph",
    "resolve_config_path", "split_ref", "strip_pin_prefix", "to_internal",
]
