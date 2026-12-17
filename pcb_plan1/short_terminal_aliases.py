"""Recover same-page aliases printed directly beside short IC terminals."""
from collections import Counter, defaultdict
import math
import re

import cv2
import numpy as np

from .closed_connector_recovery import _views
from .edarace_bridge import parse_hypergraph
from .gray_net_labels import valid_label
from .gray_port_output import merge_verified_label_groups
from .identifier_semantics import resolve_identifier
from .lead_owned_words import word_views
from .power import _red_mask, is_power_network_label

REFERENCE = re.compile(r'(?:IC|U)[0-9]+[A-Z]?')
RAIL_TOKEN = re.compile(r'(^|_)(?:VCC|VDD|VBAT|GND)(_|$)', re.IGNORECASE)


def _label_proposals(output, rgb, y_origin, box_origin, recognize):
    height,width = rgb.shape[:2]
    pixels = rgb.astype(np.int16)
    neutral = (pixels.max(2)<205) & (pixels.max(2)-pixels.min(2)<=24)
    red = _red_mask(rgb)
    proposals, jobs = [], []
    for cid, group in output['pins'].items():
        part = output['components'][cid]
        if part['type']!='box' or len(group)<3 or not REFERENCE.fullmatch(cid):
            continue
        a,b,c,d = part['bbox']
        b,d = box_origin-d,box_origin-b
        for direction in (-1,1):
            edge = a if direction<0 else c
            slots = sorted((y_origin-pin['point']['y'],pin['point']['x'],key)
                           for key,pin in group.items()
                           if 6<=direction*(pin['point']['x']-edge)<=44 and
                           b+4<=y_origin-pin['point']['y']<=d-4)
            gaps = [y1-y0 for (y0,_,_),(y1,_,_) in zip(slots,slots[1:]) if 9<=y1-y0<=46]
            if len(gaps)<2:
                continue
            pitch = float(np.median(gaps))
            for y,x,key in slots:
                ix,iy = round(x),round(y)
                if not (9<=ix<width-9 and 2<=iy<height-2):
                    continue
                lead = red[iy-1:iy+2,ix-direction*np.arange(1,9)]
                if lead.any(axis=0).sum()<7:
                    continue
                left,right = sorted((ix-direction*2,ix+direction*min(250,round(15*pitch))))
                top,bottom = math.floor(y-.8*pitch),math.ceil(y+2)
                if not (0<=left<right<=width and 0<=top<bottom<=height):
                    continue
                crop = word_views(rgb,[left,top,right,bottom],
                    near_edge='left' if direction>0 else 'right',owned_ink=neutral[top:bottom,left:right])
                if crop is None:
                    continue
                glyph = crop['glyph_bounds']
                gap = glyph[0]-x if direction>0 else x-glyph[2]
                if not -2<=gap<=max(9,.45*pitch):
                    continue
                proposals.append((cid+'.'+key.removeprefix('pin_'),tuple(glyph)))
                jobs.extend(crop['views'])
    if len(proposals)>256:
        return []
    reads = []
    for start in range(0,len(jobs),160):
        batch = jobs[start:start+160]
        output_reads = recognize(batch)
        if len(output_reads)!=len(batch):
            return []
        reads.extend(output_reads)
    claims = Counter(bounds for _,bounds in proposals)
    rows = []
    for index,(terminal,bounds) in enumerate(proposals):
        if claims[bounds]!=1:
            continue
        first,last = reads[2*index:2*index+2]
        token = first.get('text')
        if valid_label(token) and token==last.get('text') and min(first['score'],last['score'])>=.9:
            rows.append((terminal,resolve_identifier(token)[0]))
    return rows


def _source_references(rgb, item, box_origin, ocr):
    height,width = rgb.shape[:2]
    a,b,c,d = map(round,item['bbox'])
    b,d = box_origin-d,box_origin-b
    windows = [(max(0,b-49),max(0,b-2))]
    if d-b>=100:
        windows.append((min(height,d+2),min(height,d+49)))
    references = set()
    for top,bottom in windows:
        if bottom-top<8:
            continue
        patch = rgb[top:bottom,max(0,a-6):min(width,c+6)]
        if patch.size==0:
            continue
        scans = []
        for mode in (cv2.INTER_CUBIC,cv2.INTER_NEAREST):
            texts = ocr._read(cv2.resize(patch,None,fx=3,fy=3,interpolation=mode))
            scans.append([word['text'].upper() for word in texts if word['score']>=.9
                          and REFERENCE.fullmatch(word['text'].upper())])
        if len(scans[0])==1 and scans[0]==scans[1]:
            references.update(scans[0])

        pixels = patch.astype(np.int16)
        r,g,b = pixels.transpose(2,0,1)
        teal = (g>r+25) & (b>r+25) & (np.abs(g-b)<35)
        rows = np.flatnonzero(teal.sum(1)>=2)
        for span in np.split(rows,np.flatnonzero(np.diff(rows)>1)+1):
            if not 5<=len(span)<=24:
                continue
            strip = teal[span[0]:span[-1]+1]
            columns = np.flatnonzero(strip.any(0))
            for group in np.split(columns,np.flatnonzero(np.diff(columns)>max(4,len(span)//2))+1):
                if len(group)<4 or not .55<=(group[-1]-group[0]+1)/len(span)<=4.5:
                    continue
                glyph = strip[:,group[0]:group[-1]+1]
                mono = np.where(glyph[:,:,None],0,255).astype(np.uint8).repeat(3,axis=2)
                readings = ocr.recognize_symbol_views(_views(mono))
                if len(readings)!=2:
                    continue
                first,last = readings
                token = first['text'].upper()
                if (token==last['text'].upper() and REFERENCE.fullmatch(token) and
                        min(first['score'],last['score'])>=.92):
                    references.add(token)
    return references


def recover_short_terminal_aliases(output, rgb, y_origin, box_origin, ocr):
    proposals = _label_proposals(output,rgb,y_origin,box_origin,ocr.recognize_symbol_views)
    owners = defaultdict(set)
    for key,net in output['nets'].items():
        for ref in parse_hypergraph(net['hyperGraph']):
            owners[ref].add(key)
    sources = defaultdict(set)
    labels_per_terminal = defaultdict(set)
    for terminal,label in proposals:
        if len(owners[terminal])==1:
            sources[label].add(terminal)
            labels_per_terminal[terminal].add(label)
    candidates = {}
    identity_cache = {}
    for label,refs in sources.items():
        nets = set().union(*(owners[ref] for ref in refs))
        if (len(refs)!=2 or len(nets)!=2 or is_power_network_label(label) or RAIL_TOKEN.search(label)
                or any(len(labels_per_terminal[ref])!=1 for ref in refs)):
            continue
        components = {ref.rpartition('.')[0] for ref in refs}
        if len(components)!=2:
            continue
        for cid in components:
            if cid not in identity_cache:
                identity_cache[cid] = _source_references(rgb,output['components'][cid],box_origin,ocr)=={cid}
        if all(identity_cache[cid] for cid in components):
            candidates[label] = (refs,nets)
    claims = Counter(key for _,nets in candidates.values() for key in nets)
    groups = {label:sorted(refs) for label,(refs,nets) in candidates.items()
              if all(claims[key]==1 for key in nets)}
    return merge_verified_label_groups(output,groups)
