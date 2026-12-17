"""Complete-shape alternatives only for demonstrably unchanged nominal coils."""
import math
from .small_reference_words import measured_reference_bounds
from .wire_refinement import contact_colour_supported


def owned_nominal_coil_alternative(item,models,red,green):
    evidence=item.get('nominal_coil_geometry');old=item.get('pins',[])
    if (item.get('type')!='l' or item.get('visible_passive_pins') is True
            or not isinstance(evidence,dict) or evidence.get('source')!='synthesized_passive_axis_defaults'
            or item.get('bbox')!=evidence.get('bbox') or item.get('orientation')!=evidence.get('orientation')
            or len(old)!=2 or {str(p['number']) for p in old}!={'1','2'}):return None
    observed=[dict(number=p['number'],name=p.get('name'),point=list(p['point'])) for p in old]
    if observed!=evidence.get('pins'):return None
    h,w=red.shape
    for box in (evidence.get('bbox'),evidence.get('cluster_bbox')):
        if (not isinstance(box,(list,tuple)) or len(box)!=4 or any(
                type(v) not in (int,float) or not math.isfinite(v) for v in box)):return None
        a,b,c,d=math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])
        if not 0<=a<c<=w or not 0<=b<d<=h or red[b:d,a:c].any():return None
    for pin in old:
        x,y=map(round,pin['point'])
        if not 0<=x<w or not 0<=y<h:return None
        patch=(slice(max(0,y-2),y+3),slice(max(0,x-2),x+3))
        if red[patch].any() or green[patch].any():return None
        cx,cy=item.get('centre',[(evidence['bbox'][0]+evidence['bbox'][2])/2,
                                 (evidence['bbox'][1]+evidence['bbox'][3])/2])
        px,py=pin['point']
        if contact_colour_supported(red,green,dict(x=px,y=h-py),
                dict(x=2*px-cx,y=h-(2*py-cy)),h):return None
    word=measured_reference_bounds(item.get('text_anchor'),item.get('designator'))
    if (not isinstance(word,(list,tuple)) or len(word)!=4 or any(
            type(v) not in (int,float) or not math.isfinite(v) for v in word)
            or not word[0]<word[2] or not word[1]<word[3]):return None
    limit=min(64,3*min(word[2]-word[0],word[3]-word[1]));choices=[]
    for model in models:
        a,b,c,d=model['bbox']
        gap=math.hypot(max(0,a-word[2],word[0]-c),max(0,b-word[3],word[1]-d))
        if gap>limit or max(c-a,d-b)>160 or len(model.get('contacts',[]))!=2:continue
        if min(c,word[2])>max(a,word[0]) and min(d,word[3])>max(b,word[1]):continue
        choices.append(model)
    return choices[0] if len(choices)==1 else None
