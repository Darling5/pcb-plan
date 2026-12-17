"""Hash-bound, independently sourced triangular IC symbol pin names."""
import hashlib
import json
from pathlib import Path
import re


def load_triangle_template(path):
    path = Path(path)
    record = json.loads(path.read_text())
    if record.get('origin') != 'official_component_library' or record.get('subset_filename') != 'TLV172IDCK.lib':
        raise ValueError('Invalid triangular symbol provenance')
    source = path.parent/record['subset_filename']
    if source.stat().st_size > 64000:
        raise ValueError('Triangle symbol library exceeds budget')
    body = source.read_bytes()
    if hashlib.sha256(body).hexdigest() != record.get('subset_sha256'):
        raise ValueError('Triangle symbol bytes changed')
    definitions = list(re.finditer(r'^DEF (\S+)[\s\S]*?^ENDDEF', body.decode(), re.M))
    if len(definitions) != 1 or definitions[0][1] != record.get('source_definition'):
        raise ValueError('Invalid triangle definition inventory')
    block = definitions[0][0]
    aliases = re.findall(r'^ALIAS (.*)$', block, re.M)
    allowed = record.get('allowed_model')
    if not isinstance(allowed, str) or allowed not in {definitions[0][1], *(aliases[0].split() if len(aliases) == 1 else [])}:
        raise ValueError('Unverified triangle model alias')
    pins = []
    for line in block.splitlines():
        if line.startswith('X '):
            fields = line.split()
            pins.append({'number': fields[2], 'name': fields[1],
                         'position': [float(fields[3]), float(fields[4])], 'electrical_type': fields[11]})
    if pins != record.get('pins') or not 3 <= len(pins) <= 32 or len({p['number'] for p in pins}) != len(pins):
        raise ValueError('Triangle pins inconsistent with independent source')
    return {'model': allowed, 'pins': pins}
