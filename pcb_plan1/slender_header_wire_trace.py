"""Observe the first outward wire segment of a measured header terminal."""
import numpy as np

from .green_wire_layer import green_wire_mask


def trace_slender_header_wires(rgb, headers, *, allow_short_overlay=False):
    green, _ = green_wire_mask(rgb)
    pixels = rgb.astype(np.int16)
    low = pixels.min(axis=2)
    high = pixels.max(axis=2)
    grey = (high-low <= 4) & (high >= 80) & (high <= 215)
    r, g, b = np.moveaxis(pixels, 2, 0)
    weak_green = (g > r) & (abs(r-b) <= 4)
    result = []
    for header in headers:
        for pin in header["pins"]:
            side = pin.get("side",header["side"])
            dx = {"left":-1,"right":1,"top":-1,"bottom":1}.get(side)
            if dx is None:
                continue
            vertical = side in ("top","bottom")
            ink_mask, grey_mask, weak_mask = ((green.T,grey.T,weak_green.T) if vertical
                                              else (green,grey,weak_green))
            height,width = ink_mask.shape
            point = pin["point"]
            x,y = map(round,point[::-1] if vertical else point)
            if not (4<=y<height-4 and 2<=x<width-2):
                continue

            def ink(xx):
                return 0<=xx<width and ink_mask[y-1:y+2,xx].any()

            def transverse(xx):
                return any(all(ink_mask[y+s*k,xx-1:xx+2].any() for k in (2,3,4))
                           for s in (-1,1))

            entry = next((k for k in range(4) if ink(x+dx*k)), None)
            if entry is None:
                continue
            end = x+dx*entry
            bridges = []
            step = entry+1
            while step<=400:
                xx = x+dx*step
                if not 2<=xx<width-2:
                    break
                if ink(xx):
                    end = xx
                    if step>4 and transverse(xx):
                        break
                    step += 1
                    continue
                if not allow_short_overlay or step-entry<5:
                    break
                gap = next((n for n in (1,2) if
                            all(ink(xx+dx*(n+k)) for k in range(4)) and
                            all(grey_mask[y,xx+dx*k] or weak_mask[y,xx+dx*k] for k in range(n))),
                           None)
                if gap is None:
                    break
                bridges.extend([[xx+dx*k,y] for k in range(gap)])
                step += gap
            if abs(end-x)>=5:
                far = [y,end] if vertical else [end,y]
                result.append({"component":header["designator"],"pin":pin["number"],
                               "segment":[point,far],
                               "overlay_pixels":[p[::-1] for p in bridges] if vertical else bridges})
    return result
