"""Observe stacked bars and neutral outline grounds from the source raster."""

from bisect import bisect_left, bisect_right
import itertools
import math

import cv2
import numpy as np

from .vision import _iou


def strokes(mask):
    opened = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,3),np.uint8))
    contours, _ = cv2.findContours(opened,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for contour in contours:
        x,y,width,height = cv2.boundingRect(contour)
        if 4 <= width <= 120 and height <= max(2,width/3):
            if mask[y:y+height,x:x+width].any(axis=0).all():
                bars.append((x,y,width,height,x+(width-1)/2,y+(height-1)/2))
    return sorted(bars,key=lambda bar:bar[5])

def centered_stem(mask,bar,outward,spacing):
    x,y,width,height,cx,_ = bar
    center = round(cx)
    half = max(2,round(width/4))
    if center-half < 0 or center+half >= mask.shape[1]:
        return False
    face = y if outward < 0 else y+height-1
    for step in range(1,max(3,round(spacing))+1):
        row = face+step*outward
        if not 0 <= row < mask.shape[0]:
            return False
        run = np.flatnonzero(mask[row,center-half:center+half+1])
        if (not len(run) or len(run)>half+1 or np.any(np.diff(run)>1)
                or abs(float(np.median(run))-half)>1):
            return False
    return True

def observe_bars(mask):
    bars = strokes(mask)
    ys = [b[5] for b in bars]
    def near(y,radius):
        return bars[bisect_left(ys,y-radius):bisect_right(ys,y+radius)]
    for large in bars:
        if large[2] < 12:
            continue
        alignment = max(1,.08*large[2])
        for middle in near(large[5],large[2]/2):
            step = middle[5]-large[5]
            if abs(step)<3 or not .45<=middle[2]/large[2]<=.85 or abs(middle[4]-large[4])>alignment:
                continue
            outward = -1 if step>0 else 1
            if not centered_stem(mask,large,outward,abs(step)):
                continue
            for small in near(middle[5]+step,max(1,.2*abs(step))):
                if .35<=small[2]/middle[2]<=.85 and abs(small[4]-large[4])<=alignment:
                    group = (large,middle,small)
                    yield [min(b[0] for b in group),min(b[1] for b in group),
                           max(b[0]+b[2] for b in group),max(b[1]+b[3] for b in group)]

def observe_ground_bodies(rgb):
    pixels = rgb.astype(np.int16)
    masks = [(pixels.max(2)<160)&(np.ptp(pixels,axis=2)<30)]
    for channel in (2, 1, 0):
        other = [i for i in range(3) if i!=channel]
        masks.append(pixels[:,:,channel]>pixels[:,:,other].max(2)+25)
    found = []
    for mask in masks:
        for axis in (0,1):
            raster = np.ascontiguousarray(mask if axis==0 else mask.T,dtype=np.uint8)
            for box in observe_bars(raster):
                if axis:
                    box = [box[1],box[0],box[3],box[2]]
                if all(_iou(box, prior) < .5 for prior in found):
                    found.append(box)
    for proposal in observe_triangles(masks[0].astype(np.uint8)):
        if all(_iou(proposal, prior) < .5 for prior in found):
            found.append(proposal)
    return found


def observe_triangles(mask):
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return
    for index, contour in enumerate(contours):
        if tree[0,index,3] < 0 or cv2.contourArea(contour) < 10:
            continue
        vertices = cv2.approxPolyDP(contour, .05 * cv2.arcLength(contour, True), True).reshape(-1,2)
        if len(vertices) != 3:
            continue
        for a,b,apex in zip(vertices,np.roll(vertices,-1,axis=0),np.roll(vertices,-2,axis=0)):
            for axis in (0,1):
                normal = 1-axis
                width = abs(int(a[axis])-int(b[axis]))
                center = (a+b)/2
                depth = apex[normal]-center[normal]
                if (not 6 <= width <= 120 or abs(int(a[normal])-int(b[normal])) > 1
                        or not .3*width <= abs(depth) <= width
                        or abs(apex[axis]-center[axis]) > .2*width):
                    continue
                # Confirm that ink exits the base on its centerline.
                outward = -1 if depth > 0 else 1
                # A half-pixel base must round toward the stem in both directions.
                base = math.ceil(center[normal]) if outward > 0 else math.floor(center[normal])
                if not stem_visible(mask if axis == 0 else mask.T, round(center[axis]),
                                    base, outward, width):
                    continue
                # Estimate the outer extent from the interior contour. This box
                # is for association only, since it includes proportional padding.
                margin = max(1, round(width/5))
                left,top = np.maximum(vertices.min(0)-margin,0)
                right,bottom = np.minimum(vertices.max(0)+margin+1,mask.shape[::-1])
                yield [int(left), int(top), int(right-1), int(bottom-1)]

def stem_visible(mask, x, y, outward, width):
    # Narrow ink after leaving the base must continue along the axis.
    half = max(2, round(width/4))
    if x-half < 0 or x+half >= mask.shape[1]:
        return False
    narrow = 0
    for step in range(1, half+4):
        row = y+step*outward
        if not 0 <= row < mask.shape[0]:
            return False
        ink = np.flatnonzero(mask[row,x-half:x+half+1])
        if not len(ink) or np.any(np.diff(ink)>1):
            return False
        if len(ink) <= half+1:
            if abs(float(np.median(ink))-half)>1.5:
                return False
            narrow += 1
            if narrow == 3:
                return True
        elif narrow:
            return False
    return False


def append_source_ground_bodies(official, rgb, origin):
    """Append independently visible components without inferring terminals."""
    components = official["components"]
    added = []
    numbers = itertools.count(1)
    for x, y, right, bottom in observe_ground_bodies(rgb):
        box = [x, origin - bottom, right, origin - y]
        if any(_iou(box, existing["bbox"]) >= (.25 if existing["type"] == "gnd" else .5)
               for existing in components.values()):
            continue
        key = f"GND_AUTO_{next(numbers)}"
        while key in components:
            key = f"GND_AUTO_{next(numbers)}"
        components[key] = dict(Name=key, name=key, type="gnd", value="GND", bbox=box)
        added.append(key)
    return added
