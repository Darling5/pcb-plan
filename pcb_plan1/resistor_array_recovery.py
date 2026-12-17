"""Observe enclosed parallel rectangular resistor rows from symbol ink."""
from collections import Counter, defaultdict
import re
import statistics

import cv2
import numpy as np

from .lead_owned_words import word_views
from .power import _red_mask

def _observe(red):
    contours, hierarchy = cv2.findContours(red.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    groups = defaultdict(list)
    for index, contour in enumerate(contours):
        parent = int(hierarchy[0,index,3])
        if parent < 0:
            continue
        x,y,w,h = cv2.boundingRect(contour)
        if 5<=h<=30 and 2<=w/h<=5 and cv2.contourArea(contour)>=.82*w*h:
            groups[parent].append((x,y,w,h))
    result=[]
    for parent, rows in groups.items():
        rows.sort(key=lambda row:row[1])
        if len(rows)!=4:
            continue
        if max(max(col)-min(col) for col in zip(*(r[0:1]+r[2:] for r in rows)))>2:
            continue
        y_centers=[y+h/2 for _,y,_,h in rows]
        gaps=np.diff(y_centers)
        if min(gaps)<=max(row[3] for row in rows)+3 or np.ptp(gaps)>2:
            continue
        result.append(dict(rows=rows,centers=y_centers,parent_bbox=cv2.boundingRect(contours[parent])))
    return result

# KiCad Device:R_Pack04 physical terminal names, verified against the
# embedded symbol definition in Cynthion hardware r1.4.0.
PACK04_NAMES = dict(zip("12345678", ("R1.1", "R2.1", "R3.1", "R4.1",
                                      "R4.2", "R3.2", "R2.2", "R1.2")))


def _read_array(array, rgb, red, teal, ocr):
    left, top, width, height = array["parent_bbox"]
    row_left, _, row_width, _ = array["rows"][0]
    choices = (range(row_left-12, row_left), range(row_left+row_width, row_left+row_width+12))
    if left < 2 or top < 56 or left+width+1 >= rgb.shape[1]:
        return None
    x1, x2 = [max(columns, key=lambda x: red[top:top+height,x].sum()) for columns in choices]
    if x1 < 34 or x2+34 >= rgb.shape[1]:
        return None
    caption = rgb[top-55:top-1,x1-34:x2+34].copy()
    caption[~teal[top-55:top-1,x1-34:x2+34]] = 255
    references = []
    for mode in (cv2.INTER_CUBIC, cv2.INTER_NEAREST):
        reads = ocr._read(cv2.resize(caption,None,fx=3,fy=3,interpolation=mode))
        references.append([row["text"] for row in reads
                           if row["score"]>=.9 and re.fullmatch(r"RN[1-9][0-9]*",row["text"])])
    if len(references[0])!=1 or references[0]!=references[1]:
        return None

    pins = []
    for center in array["centers"]:
        y = round(center)
        top_digit,bottom_digit = y-22,y-1
        intervals = ((left-1,x1-1),(x2+2,left+width+1))
        row_pins = []
        for side,(a,c) in enumerate(intervals):
            bounds = (a,top_digit,c,bottom_digit)
            glyph = word_views(rgb,bounds,owned_ink=red[top_digit:bottom_digit,a:c].copy())
            if not glyph:
                return None
            reads = ocr.recognize_symbol_views(glyph["views"])
            if len(reads)!=2 or reads[0]["text"]!=reads[1]["text"] or min(r["score"] for r in reads)<.85:
                return None
            number = reads[0]["text"]
            endpoints = []
            for yy in range(y-2,y+3):
                line = np.flatnonzero(red[yy,left:left+width])+left
                for run in np.split(line,np.flatnonzero(np.diff(line)>1)+1):
                    if len(run)<6:
                        continue
                    if side==0 and run[0]<x1-6 and run[-1]>=x1-2:
                        endpoints.append((int(run[0]),yy))
                    if side==1 and run[-1]>x2+6 and run[0]<=x2+2:
                        endpoints.append((int(run[-1]),yy))
            if not endpoints or max(max(col)-min(col) for col in zip(*endpoints))>2:
                return None
            row_pins.append((number,[statistics.median(col) for col in zip(*endpoints)]))
        pins.append(row_pins)
    if tuple(tuple(n for n,_ in row) for row in pins)!=(("1","8"),("2","7"),("3","6"),("4","5")):
        return None
    return references[0][0], (x1,top,x2,top+height), [pin for row in pins for pin in row]


def recover_resistor_arrays(document, rgb, y_origin, box_origin, ocr):
    """Add a fully read array while preserving existing electrical ownership."""
    red = _red_mask(rgb)
    observed = _observe(red)
    if not 1 <= len(observed) <= 16:
        return []
    r,g,b = np.moveaxis(rgb.astype(np.int16),2,0)
    teal = (g>r+25) & (b>r+25) & (np.abs(g-b)<35)
    proposals = [row for array in observed if (row:=_read_array(array,rgb,red,teal,ocr))]
    counts = Counter(ref for ref,_,_ in proposals)
    recovered = []
    for ref,(a,b,c,d),pins in proposals:
        if ref in document["components"] or counts[ref]!=1:
            continue
        bbox = [a,box_origin-d,c,box_origin-b]
        if any(min(c,x2)>max(a,x1) and min(bbox[3],y2)>max(bbox[1],y1)
               for item in document["components"].values() if item["type"]=="box"
               for x1,y1,x2,y2 in [item["bbox"]]):
            continue
        document["components"][ref] = dict(Name=ref,name=ref,type="box",value=None,bbox=bbox)
        document["pins"][ref] = {
            "pin_"+number: dict(pinname=PACK04_NAMES[number],point=dict(x=x,y=y_origin-y))
            for number,(x,y) in pins
        }
        recovered.append(ref)
    return recovered
