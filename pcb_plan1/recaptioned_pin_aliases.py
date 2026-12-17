"""Attach a newly measured pin to a uniquely corroborated printed signal."""

from collections import Counter, defaultdict

from .edarace_bridge import parse_hypergraph
from .power import is_power_network_label
from .short_terminal_aliases import RAIL_TOKEN, _label_proposals, _source_references


def attach_recaptioned_pin_aliases(document, rgb, y_origin, box_origin, recovered, ocr):
    pending = {f"{row['component']}.{row['pin']}" for row in recovered if row["net"] is None}
    if not pending:
        return []
    members = {key: parse_hypergraph(net["hyperGraph"]) for key, net in document["nets"].items()}
    owners = defaultdict(set)
    for key, terminals in members.items():
        for terminal in terminals:
            owners[terminal].add(key)
    labels, terminals = defaultdict(set), defaultdict(set)
    for terminal, label in _label_proposals(document, rgb, y_origin, box_origin,
                                            ocr.recognize_symbol_views):
        labels[terminal].add(label)
        terminals[label].add(terminal)

    claims = []
    verified_bodies = {}
    for terminal in sorted(pending):
        if owners[terminal] or len(labels[terminal]) != 1:
            continue
        label = next(iter(labels[terminal]))
        if len(terminals[label]) != 2 or is_power_network_label(label) or RAIL_TOKEN.search(label):
            continue
        peer = next(iter(terminals[label] - {terminal}))
        if len(owners[peer]) != 1 or labels[peer] != {label}:
            continue
        key = next(iter(owners[peer]))
        if members[key] != [peer] or document["nets"][key]["edges"]:
            continue
        source_body = terminal.rpartition(".")[0]
        peer_body = peer.rpartition(".")[0]
        if peer_body == source_body:
            continue
        if peer_body not in verified_bodies:
            item = document["components"][peer_body]
            verified_bodies[peer_body] = _source_references(rgb, item, box_origin, ocr) == {peer_body}
        if verified_bodies[peer_body]:
            claims.append((key, terminal, peer, label))
    counts = Counter(key for key, _, _, _ in claims)
    changes = []
    for key, terminal, peer, label in claims:
        if counts[key] == 1:
            document["nets"][key]["hyperGraph"] = f"({peer},{terminal})"
            changes.append(dict(net=key, pin=terminal, peer=peer, label=label))
    return changes
