"""Read hash-bound official generic connector data, never schematic answers."""
import hashlib
import json
from pathlib import Path
import re


def load_plain_templates(manifest_path, observed_count):
    if type(observed_count) is not int or not 6 <= observed_count <= 64:
        raise ValueError('Unsupported observed contact count')
    path = Path(manifest_path)
    record = json.loads(path.read_text())
    if record.get('origin') != 'official_component_library' or record.get('library_filename') != 'Connector_Generic.lib':
        raise ValueError('Invalid generic library provenance')
    source = path.parent/'Connector_Generic.lib'
    if source.stat().st_size > 1000000:
        raise ValueError('Generic library size exceeds budget')
    body = source.read_bytes()
    if hashlib.sha256(body).hexdigest() != record.get('sha256'):
        raise ValueError('Generic library content changed')
    result = []
    for match in re.finditer(r'^DEF (\S+)[\s\S]*?^ENDDEF', body.decode(), re.M):
        if not re.fullmatch(r'Conn_02x[0-9]{2}_(Odd_Even|Counter_Clockwise|Top_Bottom)', match[1]):
            continue
        pins = []
        for line in match[0].splitlines():
            if line.startswith('X '):
                fields = line.split()
                pins.append({'number': fields[2], 'name': fields[1],
                             'position': [float(fields[3]), float(fields[4])]})
        if len(pins) == observed_count:
            result.append({'model': match[1], 'pins': pins})
    if not 1 <= len(result) <= 64:
        raise ValueError('No bounded generic connector templates')
    return result
