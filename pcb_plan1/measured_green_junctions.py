"""Read-only junction observations using stroke width and filled cores.

The caller must still exclude symbol/text ink and validate terminal ownership.
These bulge observations do not authorize network changes or classify bus entries.
"""
import numpy as np
import cv2

from .wire import _runs, junction_dots


def normal_stroke_width(mask,run,horizontal):
    """Estimate a run's narrow, repeatedly observed width away from its bulges."""
    samples=[];height,width=mask.shape
    positions=sorted(set(map(round,np.linspace(run['a'],run['b'],17))))
    for along in positions:
        x,y=(along,round(run['fixed'])) if horizontal else (round(run['fixed']),along)
        if not (0<=x<width and 0<=y<height and mask[y,x]):continue
        size=1
        for direction in (-1,1):
            for step in range(1,21):
                xx,yy=(x,y+direction*step) if horizontal else (x+direction*step,y)
                if not (0<=xx<width and 0<=yy<height and mask[yy,xx]):break
                size+=1
        samples.append(size)
    if len(samples)<3:return run['thickness']
    # A local dot can occupy more than half a short run. A lower quartile
    # requires repeated thin-stroke evidence instead of trusting one thin pixel.
    return sorted(samples)[len(samples)//4]


def observe_stroke_junctions(mask,horizontal_runs,vertical_runs,dot_quadrant_min=8):
    """Classify existing crossings by a resolved core relative to stroke width.

    Legacy quadrant counts locate candidates; filled-core evidence determines
    the measured-mode verdict without lowering a diagram-specific area cutoff.
    """
    mask=np.asarray(mask)
    if mask.ndim!=2 or mask.dtype!=np.bool_:raise ValueError('Boolean observed wire mask required')
    byte=mask.astype(np.uint8);runs=[];corrections=[]
    for horizontal,source_runs in ((True,horizontal_runs),(False,vertical_runs)):
        current=[]
        for run in source_runs:
            measured=normal_stroke_width(mask,run,horizontal)
            current.append({**run,'thickness':measured})
            if measured!=run['thickness']:
                corrections.append(dict(horizontal=horizontal,run=dict(run),normal_width=measured))
        runs.append(current)
    radii=cv2.distanceTransform(byte,cv2.DIST_L2,5)
    nodes=junction_dots(byte,*runs,dot_quadrant_min=dot_quadrant_min);unfilled=[]
    for node in nodes:
        x,y=map(round,node['point'])
        widths=[run['thickness'] for horizontal,group in zip((True,False),runs) for run in group
                if abs(run['fixed']-(y if horizontal else x))<=.5
                and run['a']<=(x if horizontal else y)<=run['b']]
        radius=float(radii[y,x])
        # An arc or hollow ring can add quadrant ink without a filled core.
        # Reuse the existing disk observer's 3px resolved-core floor and also
        # require the core to be wider than the ordinary crossing strokes.
        if radius<max(3.,max(widths,default=3)):
            if node['connected'] is True:unfilled.append(dict(point=node['point'],core_radius=radius))
            node['connected']=False
        else:
            # A resolved filled core is independent evidence. Small printed
            # disks can have fewer quadrant pixels than a fixed area threshold.
            node['connected']=True;node['core_radius']=radius
    return dict(nodes=nodes,width_corrections=corrections,unfilled_candidates=unfilled,
                network_mutation_authorized=False,ownership_validation_required=True)


def observe_green_junctions(mask):
    mask=np.asarray(mask)
    if mask.ndim!=2 or mask.dtype!=np.bool_:raise ValueError('Boolean observed green mask required')
    byte=mask.astype(np.uint8)
    return observe_stroke_junctions(mask,_runs(byte,True,7,5),_runs(byte,False,7,5))
