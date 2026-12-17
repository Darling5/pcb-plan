"""Recover complete printed pin pairs using measured slots and model pin facts."""
from collections import Counter
import math
import re

import numpy as np

from .closed_connector_recovery import _views
from .identifier_semantics import resolve_identifier
from .lead_owned_words import agreed_word, word_views
from .pin_bank_numbers import views_without_frame
from .power import _red_mask
from .terminal_bank_library import name_ids
from .visible_ic_pins import LABEL, NUMBER, _horizontal_leads


def _compatible_name(text, number, table):
    literal = resolve_identifier(text)[0]
    lookup = {'SWD': 'SWDIO', 'VREG_IN': 'VREG_VIN', 'VREG_OUT': 'VREG_VOUT'}.get(literal, literal)
    if number in name_ids(lookup, table)[0]:
        return literal
    # Some schematics omit the ADC suffix, while others replace its separator.
    observed = re.fullmatch(r'(GPIO\d+)(?:_ADC(\d+))?', literal)
    expected = re.fullmatch(r'(GPIO\d+)/ADC(\d+)', table.get(number, ''))
    if observed and expected and observed[1] == expected[1] and observed[2] in (None, expected[2]):
        return literal
    return None


def _model_confirmed(rgb, item, detections, texts, model, recognize):
    a, b, c, d = item['bbox']
    confirmed = 0
    for word in texts:
        if word.get('text') != model or word.get('score', 0) < .95:
            continue
        x, y, z, w = word['bbox']
        mid, centre = (x+z)/2, (y+w)/2
        if not (a+.15*(c-a)<mid<c-.15*(c-a) and b-65<centre<d+65):
            continue
        if any(other is not item and other['type']=='box' and
               other['bbox'][0] <= mid <= other['bbox'][2] and
               other['bbox'][1] <= centre <= other['bbox'][3] for other in detections):
            continue
        left, top, right, bottom = map(round, (x-4, y-4, z+4, w+4))
        if not (0 <= left < right <= rgb.shape[1] and 0 <= top < bottom <= rgb.shape[0]):
            continue
        reads = recognize(_views(rgb[top:bottom, left:right]))
        if len(reads)==2 and all(read.get('text')==model and read.get('score', 0)>=.95 for read in reads):
            confirmed += 1
    return confirmed == 1


def _read_pairs(rgb, item, table, recognize):
    box = item['bbox']
    a, _, c, _ = box
    red = _red_mask(rgb)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    teal = (g>r+25) & (b>r+25) & (np.abs(g-b)<35)
    anchors = [pin['point'] for pin in item['pins']]
    proposals, jobs = [], []
    for side in ('left', 'right'):
        slots = _horizontal_leads(red, box, side, require_complete=True)
        seeded = [x for x,y in slots if any(math.dist((x,y),point)<=2.5 for point in anchors)]
        slots = [(x,y) for x,y in slots if sum(abs(x-other)<=2 for other in seeded)>=3]
        gaps = [y1-y0 for (_,y0),(_,y1) in zip(slots,slots[1:]) if y1-y0>=8]
        if not gaps:
            continue
        pitch = min(gaps)
        edge = round(a if side=='left' else c)
        for x,y in slots:
            left,right = sorted((round(x)+(-4 if side=='left' else 5),
                                 edge+(4 if side=='left' else -4)))
            number = views_without_frame(rgb,red,[left,math.floor(y-.9*pitch),right,math.floor(y)],edge,side)
            u,v = math.ceil(a)+3,math.floor(c)-3
            top,bottom = math.floor(y-.45*pitch),math.ceil(y+.45*pitch)
            name = word_views(rgb,[u,top,v,bottom],near_edge=side,owned_ink=teal[top:bottom,u:v])
            if number is not None and name is not None:
                proposals.append([x,y])
                jobs.extend(number+name['views'])
    if not proposals or len(proposals)>128:
        return []
    readings = []
    for index in range(0,len(jobs),160):
        batch = jobs[index:index+160]
        result = recognize(batch)
        if len(result)!=len(batch):
            return []
        readings.extend(result)
    confirmed = []
    for index,point in enumerate(proposals):
        offset = index*4
        number = agreed_word(readings[offset:offset+2],NUMBER)
        name = agreed_word(readings[offset+2:offset+4],LABEL)
        if number and name and (literal := _compatible_name(name,number,table)):
            confirmed.append(dict(number=number,name=literal,point=point))
    counts = Counter(row['number'] for row in confirmed)
    return [row for row in confirmed if counts[row['number']]==1]


def recover_printed_pin_banks(detections, rgb, texts, facts, recognize):
    model, table = facts['model'], facts['pins']
    if not any(word.get('text')==model for word in texts):
        return []
    updates = []
    for item in detections:
        if item['type']!='box' or item.get('name')!=model or not item.get('pins'):
            continue
        if not _model_confirmed(rgb,item,detections,texts,model,recognize):
            continue
        pins = list(item['pins'])
        added, replaced = [], []
        for proposed in _read_pairs(rgb,item,table,recognize):
            number = proposed['number']
            if any(str(pin['number'])==number for pin in pins):
                continue
            neighbors = [pin for pin in pins if math.dist(pin['point'],proposed['point'])<=5]
            if neighbors:
                if len(neighbors)!=1 or str(neighbors[0]['number']) in table:
                    continue
                pins.remove(neighbors[0])
                replaced.append(str(neighbors[0]['number']))
            pins.append(proposed)
            added.append(number)
        if added:
            item['pins'] = pins
            updates.append(dict(component=item['designator'],added=added,replaced=replaced))
    return updates
