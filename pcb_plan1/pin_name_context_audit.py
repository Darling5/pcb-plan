"""Local-only audit of existing emitted pin names; no output mutations or API calls."""
from collections import Counter
import math

from .pin_name_context import checked_table, check_pin_name


def audit_existing_pin_names(output, tables):
    trusted = [table for table in tables if checked_table(table)]
    report = dict(components=[], conflicts=[], api_calls=0, output_changed=False,
                  observation_origin='emitted_pin_names_not_fresh_ocr',
                  trusted_tables=len(trusted), rejected_tables=len(tables)-len(trusted))
    for cid, component in output['components'].items():
        if component['type'] != 'box':
            continue
        labels = {v.upper() for k in ('name','Name','value')
                  if isinstance((v := component.get(k)), str) and v}
        hits = [t for t in trusted if labels & {a.upper() for a in t.get('model_aliases', [])}]
        models = {alias.upper() for t in hits for alias in t['model_aliases'] if alias.upper() in labels}
        packages = {t['package'] for t in hits}
        row = dict(component=cid, observed_model_fields=sorted(labels), pin_states={})
        report['components'].append(row)
        if len(models) != 1 or len(packages) != 1:
            row['reason'] = 'verified_model_package_missing_or_ambiguous'
            continue
        model, package = next(iter(models)), next(iter(packages))
        row.update(model=model, package=package)
        states = Counter()
        group = output['pins'].get(cid, {})
        for key, pin in group.items():
            point = pin['point']
            neighbors = sorted(((other_key, other_pin) for other_key, other_pin in group.items()
                if other_key != key), key=lambda pair: math.dist(
                    [point['x'], point['y']], [pair[1]['point']['x'], pair[1]['point']['y']]))[:4]
            neighbor_names = {k.removeprefix('pin_'): [p.get('pinname', '')] for k,p in neighbors}
            result = check_pin_name(model, package, key.removeprefix('pin_'),
                                    [pin.get('pinname', '')], hits, neighbor_names)
            states[result['status']+':'+result['reason']] += 1
            if result['status'] == 'name_conflict':
                # Emitted names may themselves come from a library: they are not raw OCR.
                # Require a later fresh image review before this can reach an external model.
                result['evidence']['local_checks_passed'] = False
                result['evidence']['observation_origin'] = report['observation_origin']
                report['conflicts'].append(dict(component=cid, pin=key, **result))
        row['pin_states'] = dict(states)
    return report
