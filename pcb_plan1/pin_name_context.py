"""Local part/package/pin-table checks; no geometry creation or automatic API use."""
import hashlib
from pathlib import Path


def checked_table(record):
    """Only an explicitly curated, hash-bound reference may supply name candidates."""
    if record.get('origin') not in {'manufacturer_datasheet', 'official_component_library'}:
        return False
    path = Path(record.get('reference_file', ''))
    return (path.is_file() and isinstance(record.get('reference_sha256'), str)
            and hashlib.sha256(path.read_bytes()).hexdigest() == record['reference_sha256'])


def check_pin_name(model, package, number, readings, tables, neighbors=None):
    """Resolve exact agreement locally; otherwise describe a bounded name conflict."""
    if not all(isinstance(s, str) and s for s in (model, package, number)):
        return dict(status='unresolved', reason='model_package_or_number_missing')
    if (not isinstance(readings, list) or not 1 <= len(readings) <= 8
            or any(not isinstance(s, str) or not 1 <= len(s) <= 80 for s in readings)):
        return dict(status='unresolved', reason='invalid_readings')
    # No prefix matching: package variants can assign different functions to one ball ID.
    matched = [t for t in tables if model.upper() in [a.upper() for a in t.get('model_aliases', [])]
               and package.upper() == t.get('package', '').upper() and checked_table(t)]
    if not matched:
        return dict(status='unresolved', reason='verified_model_package_table_missing')
    candidates = [t['pins'][number] for t in matched if number in t.get('pins', {})]
    if not candidates:
        return dict(status='unresolved', reason='pin_missing_from_verified_table')
    if any(not isinstance(s, str) or not 1 <= len(s) <= 80 for s in candidates):
        return dict(status='unresolved', reason='invalid_table_names')
    candidates = sorted(set(candidates))
    neighbor_evidence = []
    for pin, observations in (neighbors or {}).items():
        expected = {t['pins'][pin] for t in matched if pin in t.get('pins', {})}
        if expected and observations:
            agreement = all(s in expected for s in observations)
            neighbor_evidence.append(dict(pin_number=pin, readings=list(observations),
                                          allowed_names=sorted(expected), agreement=agreement))
    if any(not row['agreement'] for row in neighbor_evidence):
        return dict(status='unresolved', reason='neighbor_conflicts_require_part_package_review',
                    neighbors=neighbor_evidence)
    if len(candidates) == 1 and all(s == candidates[0] for s in readings):
        return dict(status='local_accept', name=candidates[0], reason='verified_table_and_image_agree')
    return dict(status='name_conflict', evidence=dict(model=model, package=package, pin_number=number,
        allowed_names=candidates, readings=readings, neighbors=neighbor_evidence,
        source_refs=[dict(file=t['reference_file'], sha256=t['reference_sha256'],
                          origin=t['origin'], url=t.get('source_url')) for t in matched],
        local_checks_passed=True), reason='verified_table_ocr_disagreement')
