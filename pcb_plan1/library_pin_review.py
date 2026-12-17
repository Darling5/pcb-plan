"""Offline arbitration prototype; shared OCR views are not independent proof."""
import copy
import math
from collections import Counter


def review_library_group(item, first, second, tolerance=2, *, preserve_supported=False):
    if not isinstance(preserve_supported, bool) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid library review options')
    old = item.get('pins', [])
    report = dict(accepted=False, reason='untrusted_origin', views_are_not_independent=True)
    if item.get('pin_candidate_origin') != 'library_edge_candidates':
        return copy.deepcopy(old), report
    counts = [Counter(p['number'] for p in view) for view in (first, second)]
    agreed = []
    for pin in first:
        if counts[0][pin['number']] != 1 or counts[1][pin['number']] != 1:
            continue
        other = next(p for p in second if p['number'] == pin['number'])
        if pin['name'] == other['name'] and math.dist(pin['point'], other['point']) <= tolerance:
            agreed.append(pin)
    if len(agreed) < 8 or len(agreed) <= len(old):
        report['reason'] = 'insufficient_joint_coverage'
        return copy.deepcopy(old), report
    if any(sum(math.dist(p['point'], q['point']) <= tolerance for q in agreed) != 1 for p in agreed):
        report['reason'] = 'ambiguous_physical_owners'
        return copy.deepcopy(old), report
    supported = {(p['number'], p['name']) for p in first+second}
    agreed_ids = {(p['number'], p['name']) for p in agreed}
    protected = {(p['number'], p['name']) for p in old} & supported
    preserved = []
    if not protected <= agreed_ids:
        if not preserve_supported:
            report['reason'] = 'would_drop_image_supported_identity'
            return copy.deepcopy(old), report
        for identity in protected-agreed_ids:
            originals = [p for p in old if (p['number'], p['name']) == identity]
            observations = [p for p in first+second if (p['number'], p['name']) == identity]
            if (len(originals) != 1 or any(p['number'] == identity[0] for p in agreed) or
                    any(math.dist(p['point'], q['point']) <= tolerance for p in observations for q in agreed)):
                report['reason'] = 'protected_identity_conflict'
                return copy.deepcopy(old), report
            preserved.append(originals[0])
    preserved.sort(key=lambda p: (p['number'], p['name']))
    report.update(accepted=True, reason='joint_image_evidence', old_count=len(old),
                  joint_count=len(agreed), protected_identities=len(protected),
                  preserved_without_dual_consensus=copy.deepcopy(preserved))
    return copy.deepcopy(agreed+preserved), report
