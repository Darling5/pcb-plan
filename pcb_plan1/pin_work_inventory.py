"""Explicit bounded work inventory; bank coverage is evidence, not pin creation."""
import math

from .segment import _rectangle_red_coverage
from .visible_ic_pins import _horizontal_leads, pin_box_reference_credible


def bank_coverage(item, red):
    a, b, c, d = item['bbox']
    leads = {side: [list(p) for p in _horizontal_leads(red, [a, b, c, d], side, require_complete=True)]
             for side in ('left', 'right')}
    for side, name in (('left', 'top'), ('right', 'bottom')):
        leads[name] = [[y, x] for x, y in _horizontal_leads(red.T, [b, a, d, c], side, require_complete=True)]
    points = [p['point'] for p in item.get('pins', []) if isinstance(p.get('point'), (list, tuple))
              and len(p['point']) == 2]
    all_leads = [(side, index, point) for side, rows in leads.items() for index, point in enumerate(rows)]
    covered = set()
    for pin in points:
        matches = [(side, index) for side, index, point in all_leads if math.dist(pin, point) <= 3]
        if len(matches) == 1:
            side, index = matches[0]
            if sum(math.dist(other, leads[side][index]) <= 3 for other in points) == 1:
                covered.add((side, index))
    return {side: dict(measured_leads=len(rows), existing_unique_matches=sum((side, i) in covered for i in range(len(rows))),
                      uncovered_points=[point for i, point in enumerate(rows) if (side, i) not in covered])
            for side, rows in leads.items()}


def plan_pin_work(detections, red, dark, allow_lateral=False, allow_geometry_models=False,
                  review_library=False, limit=32, baseline_limit=8):
    rows, eligible = [], []
    for index, item in enumerate(detections):
        if item.get('type') != 'box':
            continue
        reviewing = bool(review_library and item.get('pins') and
                         item.get('pin_candidate_origin') == 'library_edge_candidates')
        row = dict(index=index, reference=item.get('designator'), pins=len(item.get('pins', [])),
                   body_red_coverage=_rectangle_red_coverage(red, item['bbox']),
                   banks=bank_coverage(item, red), execution='not_scheduled')
        if item.get('pins') and not reviewing:
            row['reason'] = 'existing_group_requires_bank_review'
        elif not pin_box_reference_credible(item, red, dark, allow_lateral, allow_geometry_models):
            row['reason'] = 'untrusted_reference'
        else:
            row['reason'] = 'eligible_library_review' if reviewing else 'eligible_empty_group'
            eligible.append(index)
        rows.append(row)
    exceeded = len(eligible) > limit
    selected = eligible[:min(baseline_limit, limit)] if exceeded else eligible
    for row in rows:
        if row['index'] in selected:
            row['execution'] = 'scheduled'
        elif row['index'] in eligible:
            row['execution'] = 'deferred_budget'
    warnings = [dict(type='ic_box_inventory_budget_exceeded', eligible=len(eligible), limit=limit,
                     baseline_fallback=len(selected))] if exceeded else []
    return dict(rows=rows, eligible_indices=eligible, selected_indices=selected,
                colour_supported=True, budget_exceeded=exceeded, warnings=warnings,
                boundary='Measured lead proximity only, not source coverage or permission to infer pin identities.')
