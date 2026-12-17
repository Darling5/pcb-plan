"""Topology kernel: structured perception -> official components/pins/nets JSON.

Design rules (deliberate, documented, and testable):

* Physical connectivity and logical (label) merging are two separate stages.
  A logical group can join pins that are NOT physically connected, and never
  needs a drawn wire to exist.
* An unmarked interior X crossing is left DISCONNECTED and reported, because
  silently merging every crossing is the single most destructive default.
* A junction marker with ``connected: false`` is authoritative: a later stage
  must never re-bridge that point through pin merging.
* A pin attaches to at most one connected physical region. Several disjoint
  candidate regions produce ``unattached`` plus a warning, never a silent short.
  Before that fallback, a pin that lies *on* a candidate (its own lead, or a wire
  drawn through it) is preferred: lying on ink is a drawn connection, whereas a
  candidate merely within ``snap`` is a guess.
* ``snap`` is a Euclidean tolerance for pin->wire and marker matching. Two pins
  do not merge merely because they are within ``snap``. Typed LED contacts have
  their own small raster-tolerance rules for direct symbol-to-symbol contact.
* No hard rule such as "every net needs two pins" or "a net must be physically
  connected" is imposed -- single-pin nets and dangling pins are legal.
* Designator numbering, label scope and wire-primitive splitting are NOT
  inferred here. They must be calibrated against official ground truth.

This is a deterministic reference kernel, not a trained model, and it consumes
perception output rather than pixels.
"""
from __future__ import annotations

import math

from .io_utils import require, finite

DEFAULT_SNAP = 1.0
POINT_EPS = 1e-7
CELL = 64.0

#: A pin this close to a candidate wire is *lying on* it, not merely near it.
#: Sub-pixel: absorbs rasterisation/rounding of the pin point.  Used only to
#: break a tie between disjoint candidate regions (see ``build_graph``).
PIN_ON_WIRE_EPS = 1.0
NEAR_DIRECT_CONTACT = {frozenset(("led", "gnd")): 1.5,
                       frozenset(("c", "gnd")): 2.0,
                       frozenset(("led", "box")): 8.0,
                       frozenset(("r", "box")): 5.0,
                       frozenset(("r", "net_input")): 6.0,
                       frozenset(("r", "switch")): 1.5,
                       frozenset(("gnd", "switch")): 1.5}


class UnionFind:
    def __init__(self, count):
        self.parent = list(range(count))
        self.rank = [0] * count

    def find(self, item):
        parent = self.parent
        while item != parent[item]:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left == right:
            return False
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1
        return True


def _xy(value, label):
    require(isinstance(value, (list, tuple)) and len(value) == 2
            and all(finite(v) for v in value), f"{label}: 坐标必须为两个有限数值")
    return (float(value[0]), float(value[1]))


def _point_object(value, label):
    require(isinstance(value, dict), f"{label}: point 必须为 object")
    require(finite(value.get("x")) and finite(value.get("y")),
            f"{label}: point 必须含有限数值 x/y")
    return (float(value["x"]), float(value["y"]))


def project(point, segment):
    """Distance, clamped parameter t and nearest point. Zero-length safe."""
    a, b = segment
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.dist(point, a), 0.0, a
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2
    t = min(1.0, max(0.0, t))
    return math.dist(point, (a[0] + t * dx, a[1] + t * dy)), t, (a[0] + t * dx, a[1] + t * dy)


def segment_hits(first, second, epsilon=1e-9):
    """Proper intersection points; collinear overlap returns the shared endpoints."""
    a, b = first
    c, d = second
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    denominator = rx * sy - ry * sx

    if abs(denominator) > epsilon:
        qx, qy = c[0] - a[0], c[1] - a[1]
        t = (qx * sy - qy * sx) / denominator
        u = (qx * ry - qy * rx) / denominator
        if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
            t = min(1.0, max(0.0, t))
            return [(a[0] + t * rx, a[1] + t * ry)]
        return []

    hits = []
    for point in (a, b, c, d):
        if project(point, first)[0] <= 1e-7 and project(point, second)[0] <= 1e-7:
            if not any(math.dist(point, other) <= 1e-7 for other in hits):
                hits.append(point)
    return hits


def _is_endpoint(point, segment):
    return (math.dist(point, segment[0]) <= 1e-7 or math.dist(point, segment[1]) <= 1e-7)


def _interior(point, segment):
    distance, t, _ = project(point, segment)
    return distance <= 1e-7 and 1e-6 < t < 1 - 1e-6


def _candidate_pairs(wires, cell=CELL):
    """Bounding-box grid over segments. Avoids the all-pairs blow-up on dense sheets."""
    grid = {}
    for index, (a, b) in enumerate(wires):
        x1, x2 = sorted((a[0], b[0]))
        y1, y2 = sorted((a[1], b[1]))
        for cx in range(int(math.floor(x1 / cell)), int(math.floor(x2 / cell)) + 1):
            for cy in range(int(math.floor(y1 / cell)), int(math.floor(y2 / cell)) + 1):
                grid.setdefault((cx, cy), []).append(index)
    pairs = set()
    for bucket in grid.values():
        if len(bucket) < 2:
            continue
        unique = sorted(bucket)
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                pairs.add((unique[i], unique[j]))
    return sorted(pairs)


def parse_perception(raw):
    require(isinstance(raw, dict), "perception 必须为 object")
    require(raw.get("coordinate_system") == "image_top_left",
            "coordinate_system 必须为 image_top_left（x 向右、y 向下）")
    size = raw.get("image_size")
    require(isinstance(size, list) and len(size) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size),
            "image_size 必须为 [width, height] 正整数")
    width, height = int(size[0]), int(size[1])

    components = raw.get("components")
    groups = raw.get("pins")
    require(isinstance(components, dict), "缺少 components")
    require(isinstance(groups, dict), "缺少 pins")

    for cid, component in components.items():
        require(isinstance(component, dict), f"{cid}: component 必须为 object")
        require(isinstance(component.get("type"), str), f"{cid}: type 必须为字符串")
        for field in ("name", "value"):
            require(field in component, f"{cid}: 缺少 {field}")
            require(component[field] is None or isinstance(component[field], str),
                    f"{cid}.{field} 必须为字符串或 null")
        bbox = component.get("bbox")
        require(isinstance(bbox, list) and len(bbox) == 4 and all(finite(v) for v in bbox),
                f"{cid}: bbox 必须为四个有限数值")
        require(bbox[0] < bbox[2] and bbox[1] < bbox[3],
                f"{cid}: bbox 顺序非法（要求 left<right, top<bottom）")

    pins = {}
    for cid, group in groups.items():
        require(cid in components, f"pins 引用了不存在的元件: {cid}")
        require(isinstance(group, dict), f"{cid}: pins 必须为 object")
        for key, pin in group.items():
            require(key.startswith("pin_") and len(key) > 4, f"{cid}.{key}: 要求 pin_<number>")
            require(isinstance(pin, dict), f"{cid}.{key}: pin 必须为 object")
            require(isinstance(pin.get("pinname"), str), f"{cid}.{key}: pinname 必须为字符串")
            direction = pin.get("direction")
            if direction is not None:
                direction = _xy(direction, f"{cid}.{key}.direction")
                require(math.hypot(*direction) > 0, f"{cid}.{key}.direction 不得为零向量")
            pins[(cid, key[4:])] = {"name": pin["pinname"],
                                    "point": _point_object(pin.get("point"), f"{cid}.{key}"),
                                    "direction": direction}

    wires = []
    raw_wires = raw.get("wires", [])
    require(isinstance(raw_wires, list), "wires 必须为 list")
    for index, wire in enumerate(raw_wires):
        require(isinstance(wire, list) and len(wire) == 2, f"wires[{index}] 必须恰好两个端点")
        wires.append((_xy(wire[0], f"wires[{index}][0]"), _xy(wire[1], f"wires[{index}][1]")))

    # Optional ownership of newly observed terminal leads. This restricts guesses,
    # never an exact drawn contact, and does not change global snap tolerances.
    wire_owners = {}
    raw_owners = raw.get('wire_pin_owners', [])
    require(isinstance(raw_owners, list), 'wire_pin_owners must be a list')
    for entry in raw_owners:
        require(isinstance(entry, dict), 'wire_pin_owners entries must be objects')
        index, cid, number = entry.get('wire_index'), entry.get('component'), entry.get('pin_number')
        require(type(index) is int and 0 <= index < len(wires), 'Invalid owned wire index')
        require(isinstance(cid, str) and isinstance(number, str) and (cid, number) in pins,
                'Owned wire references an unknown pin')
        require(index not in wire_owners, 'Duplicate owned wire index')
        wire_owners[index] = (cid, number)

    # Connectivity-only pieces. They take part in every physical join, but are
    # never written out as net edges -- see ``wire.extract_segments``.
    connectors = []
    raw_connectors = raw.get("connectors", [])
    require(isinstance(raw_connectors, list), "connectors 必须为 list")
    for index, item in enumerate(raw_connectors):
        require(isinstance(item, list) and len(item) == 2,
                f"connectors[{index}] 必须恰好两个端点")
        connectors.append((_xy(item[0], f"connectors[{index}][0]"),
                           _xy(item[1], f"connectors[{index}][1]")))

    junctions = []
    raw_junctions = raw.get("junctions", [])
    require(isinstance(raw_junctions, list), "junctions 必须为 list")
    for index, entry in enumerate(raw_junctions):
        require(isinstance(entry, dict), f"junctions[{index}] 必须为 object")
        require(isinstance(entry.get("connected"), bool),
                f"junctions[{index}].connected 必须为布尔值")
        junctions.append((_xy(entry.get("point"), f"junctions[{index}].point"),
                          bool(entry["connected"])))

    logical_groups = []
    raw_groups = raw.get("logical_groups", [])
    require(isinstance(raw_groups, list), "logical_groups 必须为 list")
    for index, group in enumerate(raw_groups):
        require(isinstance(group, list) and len(group) >= 1,
                f"logical_groups[{index}] 必须为非空 list")
        refs = []
        for item in group:
            require(isinstance(item, (list, tuple)) and len(item) == 2
                    and all(isinstance(part, str) for part in item),
                    "逻辑合并引用必须为 [component_id, pin_number]")
            ref = (item[0], item[1])
            require(ref in pins, f"逻辑合并引用了不存在的引脚: {ref[0]}.{ref[1]}")
            refs.append(ref)
        logical_groups.append(refs)

    return {"width": width, "height": height, "components": components, "pins": pins,
            "wires": wires, "connectors": connectors, "junctions": junctions,
            "logical_groups": logical_groups, "wire_pin_owners": wire_owners}


def _resolve_junction(junctions, point, snap):
    """A marker covering ``point``. Conflicting markers at the same spot are fatal."""
    decisions = {connected for location, connected in junctions if math.dist(location, point) <= snap}
    require(len(decisions) <= 1, f"连接点标记冲突（同一位置既有连接又有非连接）: {point}")
    if not decisions:
        return None
    return decisions.pop()


def _collinear(first, second):
    ax, ay = first[1][0] - first[0][0], first[1][1] - first[0][1]
    bx, by = second[1][0] - second[0][0], second[1][1] - second[0][1]
    length = math.hypot(ax, ay) * math.hypot(bx, by)
    return length > 1e-9 and abs(ax * by - ay * bx) <= 1e-6 * length


def build_graph(raw, y_mode="pixel_index", snap=DEFAULT_SNAP,
                edge_policy="input", box_y_mode="continuous",
                junction_tolerance=2.0, trace_wire_cuts=False):
    """Return ``(official_output, diagnostic_report)``.

    ``y_mode`` transforms pin points: ``pixel_index`` -> H-1-y, ``continuous`` -> H-y.
    ``box_y_mode`` transforms component boxes independently (default continuous).
    """
    require(y_mode in ("pixel_index", "continuous"), f"未知 y_mode: {y_mode}")
    require(box_y_mode in ("pixel_index", "continuous"), f"未知 box_y_mode: {box_y_mode}")
    require(finite(snap) and snap >= 0, "snap 必须为有限非负数")
    require(finite(junction_tolerance) and junction_tolerance >= 0,
            "junction_tolerance 必须为有限非负数")
    require(edge_policy in ("input", "split"), f"未知 edge_policy: {edge_policy}")

    data = parse_perception(raw)
    width, height = data["width"], data["height"]
    components, pins = data["components"], data["pins"]
    junctions, logical_groups = data["junctions"], data["logical_groups"]

    # Connectors join pins and wires but are not drawn edges: ``wires`` is the
    # full connectivity set, ``emitted_wire_count`` the prefix that gets reported.
    emitted_wire_count = len(data["wires"])
    wires = data["wires"] + data["connectors"]

    refs = sorted(pins)
    wire_count = len(wires)
    pin_id = {ref: wire_count + index for index, ref in enumerate(refs)}
    uf = UnionFind(wire_count + len(refs))
    cuts = [[0.0, 1.0] for _ in wires]
    cut_evidence = [[] for _ in wires] if trace_wire_cuts else None
    warnings = []
    barriers = []           # points that must never be bridged by later stages
    hit_log = []

    def mark_cut(wire_index, point, evidence):
        parameter = project(point, wires[wire_index])[1]
        cuts[wire_index].append(parameter)
        if cut_evidence is not None:
            cut_evidence[wire_index].append({"parameter": parameter, "point": list(point), **evidence})

    for i, j in _candidate_pairs(wires):
        hits = segment_hits(wires[i], wires[j])
        if not hits:
            continue
        overlap = len(hits) > 1
        for point in hits:
            override = _resolve_junction(junctions, point, junction_tolerance)
            endpoint_touch = _is_endpoint(point, wires[i]) or _is_endpoint(point, wires[j])
            interior_both = _interior(point, wires[i]) and _interior(point, wires[j])

            if override is True:
                connected = True
            elif override is False:
                connected = _collinear(wires[i], wires[j])
            elif overlap or endpoint_touch:
                connected = True     # T join / collinear overlap / shared endpoint
            else:
                connected = False    # unmarked interior X is never merged silently

            if connected:
                uf.union(i, j)
                mark_cut(i, point, {"cause": "wire_intersection", "other_wire": j,
                                   "other_emitted": j < emitted_wire_count, "override": override})
                mark_cut(j, point, {"cause": "wire_intersection", "other_wire": i,
                                   "other_emitted": i < emitted_wire_count, "override": override})
            else:
                barriers.append(point)
                if override is None and interior_both:
                    warnings.append({"type": "unresolved_crossing", "point": list(point),
                                     "wires": [i, j], "fallback": "disconnected"})
                elif override is False:
                    warnings.append({"type": "explicit_disconnection", "point": list(point),
                                     "wires": [i, j]})
            hit_log.append({"point": list(point), "wires": [i, j],
                            "connected": connected, "override": override,
                            "endpoint_touch": endpoint_touch})

    def blocked(point):
        return any(math.dist(point, barrier) <= 1e-7 for barrier in barriers)

    # --- pin -> physical region -------------------------------------------------
    close_contacts = set()
    for i, left in enumerate(refs):
        for right in refs[i + 1:]:
            if left[0] == right[0]:
                continue
            a, b = pins[left]["point"], pins[right]["point"]
            if math.dist(a, b) <= 2 and not blocked(a) and not blocked(b):
                close_contacts.update((left, right))
    attachments = {}
    for ref in refs:
        pin = pins[ref]
        point, direction = pin["point"], pin["direction"]
        candidates = []
        for index, wire in enumerate(wires):
            distance, t, nearest = project(point, wire)
            owner = data['wire_pin_owners'].get(index)
            if owner is not None and owner != ref and distance > PIN_ON_WIRE_EPS:
                continue
            limit = min(snap, 5.0) if ref in close_contacts else snap
            if distance <= limit:
                candidates.append((index, distance, t, nearest))

        roots = {uf.find(index) for index, _, _, _ in candidates}
        if len(roots) > 1:
            # A pin that lies on a candidate is a drawn connection; a candidate
            # merely within ``snap`` is a guess.  Prefer the former so a pin with
            # its own short lead is not left ``unattached`` next to a foreign wire.
            touching = [item for item in candidates if item[1] <= PIN_ON_WIRE_EPS]
            if touching:
                candidates = touching
                roots = {uf.find(index) for index, _, _, _ in candidates}
        if len(roots) > 1 and direction is not None:
            # Direction is an outward hint from the body; use it only to break ties.
            scored = []
            for index, distance, _, nearest in candidates:
                offset = (nearest[0] - point[0], nearest[1] - point[1])
                length = math.hypot(*offset)
                alignment = 1.0 if length <= 1e-9 else (
                    (offset[0] * direction[0] + offset[1] * direction[1])
                    / (length * math.hypot(*direction)))
                scored.append((index, alignment))
            best = max(alignment for _, alignment in scored)
            keep = {index for index, alignment in scored if alignment >= best - 1e-9}
            candidates = [item for item in candidates if item[0] in keep]
            roots = {uf.find(index) for index, _, _, _ in candidates}

        if len(roots) == 1:
            for index, distance, t, nearest in candidates:
                uf.union(pin_id[ref], index)
                cuts[index].append(t)
                if cut_evidence is not None:
                    cut_evidence[index].append({"parameter": t, "point": list(nearest),
                        "cause": "pin_projection", "pin": list(ref), "distance": distance})
            attachments[ref] = "attached"
        elif len(roots) > 1:
            attachments[ref] = "unattached"
            warnings.append({"type": "ambiguous_pin_attachment", "pin": list(ref),
                             "candidate_wires": sorted({index for index, _, _, _ in candidates}),
                             "fallback": "unattached"})
        else:
            attachments[ref] = "isolated"

    # --- same-coordinate pin contact -------------------------------------------
    contact_points = {}
    for i, left in enumerate(refs):
        for right in refs[i + 1:]:
            point = pins[left]["point"]
            if math.dist(point, pins[right]["point"]) <= 1e-7:
                contact_points.setdefault(point, []).append((left, right))

    for point, pairs in contact_points.items():
        if blocked(point):
            warnings.append({"type": "coincident_pins_blocked_by_disconnection",
                             "point": list(point),
                             "pins": [[a, b] for a, b in pairs],
                             "fallback": "not_merged"})
            continue
        # A direct pin-to-pin touch is physical contact, so it is merged by default.
        for left, right in pairs:
            uf.union(pin_id[left], pin_id[right])
            attachments[left] = attachments[right] = "direct_contact"

    for i, left in enumerate(refs):
        for right in refs[i + 1:]:
            if left[0] == right[0]:
                continue
            types = frozenset((components[left[0]]["type"],
                               components[right[0]]["type"]))
            tolerance = NEAR_DIRECT_CONTACT.get(types)
            if tolerance is None:
                continue
            a, b = pins[left]["point"], pins[right]["point"]
            distance = math.dist(a, b)
            if distance <= POINT_EPS or distance > tolerance:
                continue
            midpoint = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if blocked(a) or blocked(b) or blocked(midpoint):
                continue
            uf.union(pin_id[left], pin_id[right])
            attachments[left] = attachments[right] = "direct_contact"

    # --- explicit logical merge (labels resolved upstream) ---------------------
    for group in logical_groups:
        anchor = pin_id[group[0]]
        for ref in group[1:]:
            uf.union(anchor, pin_id[ref])

    clusters = {}
    for ref in refs:
        root = uf.find(pin_id[ref])
        clusters.setdefault(root, {"pins": [], "wire_ids": []})
        clusters[root]["pins"].append(ref)

    orphan_wires = []
    for index in range(wire_count):
        root = uf.find(index)
        if root in clusters:
            clusters[root]["wire_ids"].append(index)
        elif index < emitted_wire_count:
            # A connector with no pin on it has no net to belong to and is not
            # reported as an orphan: it is not an emitted wire in the first place.
            orphan_wires.append(index)
    if orphan_wires:
        warnings.append({"type": "orphan_wires", "wire_ids": orphan_wires,
                         "action": "excluded_from_pin_nets"})

    def point_origin(mode):
        return height - 1 if mode == "pixel_index" else height

    origin = point_origin(y_mode)
    box_origin = point_origin(box_y_mode)

    def out_point(point):
        return {"x": point[0], "y": origin - point[1]}

    out_components = {}
    for cid, component in components.items():
        left, top, right, bottom = component["bbox"]
        out_components[cid] = {
            "type": component["type"], "name": component.get("name"),
            "value": component.get("value"),
            "bbox": [left, box_origin - bottom, right, box_origin - top],
        }

    out_pins = {}
    for cid, number in refs:
        out_pins.setdefault(cid, {})["pin_" + number] = {
            "pinname": pins[(cid, number)]["name"],
            "point": out_point(pins[(cid, number)]["point"]),
        }

    ordered = sorted(clusters.values(), key=lambda cluster: tuple(sorted(cluster["pins"])))
    out_nets = {}
    for cluster in ordered:
        if (len(cluster["pins"]) == 1 and
                components[cluster["pins"][0][0]]["type"] == "switch" and
                not any(wire_id < emitted_wire_count for wire_id in cluster["wire_ids"])):
            continue
        edges = {}
        for wire_id in cluster["wire_ids"]:
            if wire_id >= emitted_wire_count:
                continue        # a connector joined the net but is not a drawn edge
            a, b = wires[wire_id]
            if edge_policy == "input" or math.dist(a, b) <= 1e-12:
                segments = [(a, b)]
            else:
                parameters = sorted({round(t, 10) for t in cuts[wire_id]})
                nodes = [(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) for t in parameters]
                segments = list(zip(nodes, nodes[1:]))
            for start, end in segments:
                edges[f"edge_{len(edges) + 1}"] = [out_point(start), out_point(end)]

        members = ",".join(f"{cid}.{number}" for cid, number in sorted(cluster["pins"]))
        out_nets[f"NET_{len(out_nets) + 1:04d}"] = {"hyperGraph": f"({members})", "edges": edges}

    output = {"components": out_components, "pins": out_pins, "nets": out_nets}
    report = {
        "version": "plan1-topology-v0.2",
        "source": "structured_perception_not_pixels",
        "coordinate_input": "image_top_left",
        "y_mode": y_mode,
        "box_y_mode": box_y_mode,
        "snap": snap,
        "junction_tolerance": junction_tolerance,
        "edge_policy": edge_policy,
        "counts": {
            "components": len(components), "pins": len(pins),
            "wires": emitted_wire_count, "connectors": wire_count - emitted_wire_count,
            "nets": len(out_nets), "orphan_wires": len(orphan_wires),
            "junctions": len(junctions), "logical_groups": len(logical_groups),
        },
        "pin_attachments": {f"{cid}.{number}": attachments[(cid, number)]
                            for cid, number in refs},
        "crossings": hit_log,
        "warnings": warnings,
        "limits": [
            "未标注的内部 X 交叉保守断开，可能漏掉真实连接圆点",
            "不推断网络标签作用域；logical_groups 必须由上游标签解析提供",
            "不推断官方重复 designator 编号规则",
            "不合成未知飞线，也不为直接接触的引脚造零长度 edge",
            "edge_policy=split 是按已知连接节点切分，属本地约定，须用官方 GT 校准",
            "方向仅用于打破平局，不作为唯一连通依据",
            "connectors（短残段）只参与连通，不写进 net 的 edges",
        ],
    }
    if cut_evidence is not None:
        report["wire_cut_evidence"] = [{"wire_index": i, "segment": [list(p) for p in wire],
            "emitted": i < emitted_wire_count, "orphan": i in orphan_wires,
            "cuts": cut_evidence[i]} for i, wire in enumerate(wires)]
    return output, report
