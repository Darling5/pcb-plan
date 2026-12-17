"""Experimental observed bank proposals; no identity or topology mutation."""
import copy
import math
from collections import Counter, defaultdict

import numpy as np

from .ocr_viewports import complete_number
from .partial_pin_review import lead_slots, pin_side
from .power import _red_mask
from .segment import _rectangle_red_coverage
from .visible_ic_pins import explicit_numbered_pins


def agree_bank_pins(existing, views):
    groups = defaultdict(list)
    for view in views:
        if view['side'] not in ('top', 'bottom') or view['turn'] not in (1, 3):
            continue
        for pin in view['pins']:
            groups[pin['number']].append((view['side'], view['turn'], pin))
    accepted, rejected = [], Counter()
    for number, observations in groups.items():
        pin = observations[0][2]
        if ({turn for _, turn, _ in observations} != {1, 3}
                or len({side for side, _, _ in observations}) != 1):
            rejected['missing_two_directions_or_ambiguous_bank'] += 1
            continue
        if any(other['name'] != pin['name'] or math.dist(other['point'], pin['point']) > 2
               for _, _, other in observations):
            rejected['conflicting_name_or_position'] += 1
            continue
        if any(old['number'] == number or math.dist(old['point'], pin['point']) <= 3 for old in existing):
            rejected['existing_identity_or_contact'] += 1
            continue
        accepted_pin = copy.deepcopy(pin)
        accepted_pin['supporting_evidence'] = [copy.deepcopy(p['source_evidence'])
                                               for _, _, p in observations if 'source_evidence' in p]
        accepted.append(accepted_pin)
    final = [p for p in accepted if not any(q is not p and math.dist(p['point'], q['point']) <= 3
                                            for q in accepted)]
    rejected['competing_candidate_contacts'] += len(accepted)-len(final)
    return final, dict(rejected)


def propose_large_bank_pins(item, rgb, views):
    red = _red_mask(rgb)
    if _rectangle_red_coverage(red, item['bbox']) < .95:
        return dict(proposals=[], rejected={'unverified_red_body': 1}, views=[], pin_creation_authorized=False)
    pixels = rgb.astype(np.int16)
    ink = ((pixels.max(axis=2) < 190) & (pixels[:, :, 1] > pixels[:, :, 0]+25)
           & (pixels[:, :, 2] > pixels[:, :, 0]+25))
    slots = lead_slots(item, red, require_complete=True)
    associated = []
    for view_index, view in enumerate(views):
        words = [dict(w, viewport_bbox=view['crop_bbox']) for w in view['words'] if w['score'] >= .9]
        words = [w for w in words if complete_number(w)]
        trace = {}
        pins = explicit_numbered_pins(item, words, red, label_ink=ink,
                                     require_complete_numbers=True, trace=trace)
        pins = [p for p in pins if pin_side(p['point'], item['bbox']) == view['side']
                and sum(slot['side'] == view['side'] and math.dist(slot['point'], p['point']) <= 2
                        for slot in slots) == 1]
        proven = []
        for pin in pins:
            matches = [row for row in trace.get('associations', []) if row['accepted']
                       and row['number'] == pin['number'] and row['name'] == pin['name']
                       and row['point'] == pin['point']]
            if len(matches) != 1:
                continue
            row = matches[0]
            pin['source_evidence'] = dict(view=view_index, turn=view['turn'], side=view['side'],
                                         number_word=copy.deepcopy(words[row['number_source']]),
                                         name_word=copy.deepcopy(words[row['label_source']]))
            proven.append(pin)
        associated.append(dict(side=view['side'], turn=view['turn'], pins=proven))
    proposals, rejected = agree_bank_pins(item.get('pins', []), associated)
    return dict(proposals=proposals, rejected=rejected, views=associated, pin_creation_authorized=False)
