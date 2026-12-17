"""Image-only zigzag stroke/contact measurements; no graph edit authority."""
import cv2
import numpy as np
from scipy.signal import find_peaks

from .power import _red_mask
from .short_wire_review import raw_colour_connected


def zigzag_resistor_models(rgb):
    pixels = rgb.astype(np.int16)
    red = _red_mask(rgb).astype(np.uint8)
    green = (pixels[:, :, 1] > pixels[:, :, 0]+25) & (pixels[:, :, 1] > pixels[:, :, 2]+25)
    ink = (np.maximum(pixels[:, :, 0], pixels[:, :, 1]) > pixels[:, :, 2]+25) & (pixels.max(axis=2)-pixels.min(axis=2) > 25)
    _, conductive = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    models = []
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        x, y, width, height = map(int, (x, y, width, height))
        horizontal = width >= height
        length, thickness = (width, height) if horizontal else (height, width)
        if not (24 <= length <= 400 and 6 <= thickness <= 90 and 2.5*thickness <= length <= 14*thickness):
            continue
        if x < 3 or y < 3 or x+width+3 >= red.shape[1] or y+height+3 >= red.shape[0]:
            continue
        component = labels[y:y+height, x:x+width] == label
        view = component if horizontal else component.T
        columns = [np.flatnonzero(view[:, i]) for i in range(length)]
        if any(not 1 <= len(column) <= 8 or np.any(np.diff(column) > 1) for column in columns):
            continue
        profile = np.array([float(column.mean()) for column in columns])
        amplitude = float(np.quantile(profile, .9)-np.quantile(profile, .1))
        if amplitude < 4:
            continue
        prominence = max(3, amplitude*.55)
        peaks, _ = find_peaks(profile, prominence=prominence)
        troughs, _ = find_peaks(-profile, prominence=prominence)
        extrema = sorted([(int(i), 1) for i in peaks]+[(int(i), -1) for i in troughs])
        if not (5 <= len(extrema) <= 16 and len(peaks) >= 2 and len(troughs) >= 2):
            continue
        if any(a[1] == b[1] for a, b in zip(extrema, extrema[1:])):
            continue
        spacing = np.diff([i for i, _ in extrema])
        median_spacing = float(np.median(spacing))
        if median_spacing < 4 or np.max(np.abs(spacing-median_spacing)) > .35*median_spacing:
            continue
        high, low = float(np.median(profile[peaks])), float(np.median(profile[troughs]))
        swing = high-low
        axis = (high+low)/2
        ends = [float(np.median(profile[:3])), float(np.median(profile[-3:]))]
        if (swing < 4 or max(abs(v-axis) for v in ends) > max(2, .15*swing)
                or np.ptp(profile[peaks]) > max(2, .2*swing)
                or np.ptp(profile[troughs]) > max(2, .2*swing)):
            continue
        residuals, slope_ratios = [], []
        valid = True
        for (a, _), (b, _) in zip(extrema, extrema[1:]):
            leg = profile[a:b+1]
            rms = float(np.sqrt(np.mean((leg-np.linspace(leg[0], leg[-1], len(leg)))**2)))
            steps = np.abs(np.diff(leg))
            count = max(2, len(steps)//3)
            middle = float(np.median(steps[count:-count])) if len(steps) > 2*count else float(np.median(steps))
            ratios = [float(np.median(side))/middle if middle else 0 for side in (steps[:count], steps[-count:])]
            residuals.append(rms)
            slope_ratios.append(ratios)
            if rms > max(1.25, .08*swing) or min(ratios) < .55 or max(ratios) > 1.7:
                valid = False
                break
        if not valid:
            continue
        deviation = np.abs(profile-axis)
        core = np.flatnonzero(deviation > max(2, .15*swing))
        if not len(core) or core[0] < 3 or core[-1] > length-4:
            continue
        # Contacts are existing undilated green pixels in the same ink component.
        contacts = []
        regions = set(map(int, np.unique(conductive[y:y+height, x:x+width][component])))-{0}
        if len(regions) != 1:
            continue
        region = next(iter(regions))
        for first in (True, False):
            a, b = ((x-2, x+3) if first else (x+width-3, x+width+2)) if horizontal else (x-2, x+width+2)
            c, d = (y-2, y+height+2) if horizontal else ((y-2, y+3) if first else (y+height-3, y+height+2))
            yy, xx = np.where(green[c:d, a:b] & (conductive[c:d, a:b] == region))
            if not len(xx):
                break
            xx, yy = xx+a, yy+c
            across = yy-y if horizontal else xx-x
            on_axis = np.abs(across-axis) <= 2
            xx, yy = xx[on_axis], yy[on_axis]
            if not len(xx):
                break
            along = xx if horizontal else yy
            boundary = x if horizontal else y
            if not first:
                boundary += length-1
            delta = np.abs(along-boundary)
            selected = delta == delta.min()
            contact = [float(np.median(xx[selected])), float(np.median(yy[selected]))]
            across = contact[1]-y if horizontal else contact[0]-x
            if abs(across-axis) > 2:
                break
            along = (x+2 if first else x+width-3) if horizontal else (y+2 if first else y+height-3)
            inside = [along, y+axis] if horizontal else [x+axis, along]
            if not raw_colour_connected(ink, np.zeros_like(ink), [contact, inside]):
                break
            contacts.append(contact)
        if len(contacts) != 2:
            continue
        core_bbox = ([x+int(core[0]), y, x+int(core[-1])+1, y+height] if horizontal else
                     [x, y+int(core[0]), x+width, y+int(core[-1])+1])
        models.append(dict(kind='observed_zigzag_stroke', bbox=[x, y, x+width, y+height],
                           core_bbox=core_bbox, orientation='h' if horizontal else 'v',
                           contacts=contacts, extrema=[[i, float(profile[i])] for i, _ in extrema],
                           leg_rms=residuals, shoulder_slope_ratios=slope_ratios,
                           graph_edits_authorized=False))
    return models
