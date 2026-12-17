"""Correct a port caption that absorbed the adjacent printed pin number."""
from collections import defaultdict
import math
import re

from .edarace_bridge import edges_to_lines, parse_hypergraph
from .gray_net_labels import valid_label


def correct_joined_pin_labels(output, observations):
    words = defaultdict(set)
    for terminal, label in observations:
        if valid_label(label) and label[0].isalpha():
            words[terminal].add(label)

    owners = defaultdict(list)
    for net in output['nets'].values():
        for terminal in set(parse_hypergraph(net['hyperGraph'])):
            owners[terminal].append(net)

    changed = []
    for terminal, readings in words.items():
        if len(readings) != 1 or len(owners[terminal]) != 1:
            continue
        label = next(iter(readings))
        ref, _, number = terminal.rpartition('.')
        if not re.fullmatch(r'[0-9]{1,4}', number):
            continue
        net = owners[terminal][0]
        refs = set(parse_hypergraph(net['hyperGraph']))
        segments = edges_to_lines(net['edges'])
        if len(refs) != 2 or len(segments) != 1 or len(net['edges']) != 1:
            continue
        other = next(iter(refs-{terminal}))
        port, _, port_number = other.rpartition('.')
        part = output['components'].get(port, {})
        old = number+label
        if (len(owners[other]) != 1 or part.get('type') != 'net_short' or
                part.get('value') != old):
            continue
        pin = output['pins'].get(ref, {}).get('pin_'+number)
        port_pin = output['pins'].get(port, {}).get('pin_'+port_number)
        if pin is None or port_pin is None or port_pin.get('pinname') != old:
            continue
        source, target = ((p['point']['x'],p['point']['y']) for p in (pin,port_pin))
        a,b = segments[0]
        if min(max(math.dist(a,source),math.dist(b,target)),
               max(math.dist(b,source),math.dist(a,target))) > 3:
            continue
        part['value'] = label
        for field in ('Name','name'):
            if part.get(field) == old:
                part[field] = label
        port_pin['pinname'] = label
        changed.append({'port':port,'terminal':terminal,'before':old,'after':label})
    return changed
