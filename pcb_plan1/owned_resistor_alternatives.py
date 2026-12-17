"""Independent complete contact proposals for unmeasured resistor assignments."""
import math
from .small_reference_words import measured_reference_bounds


def owned_resistor_alternative(item,models):
    if item.get('type')!='r' or item.get('visible_passive_pins') is True:return None
    word=measured_reference_bounds(item.get('text_anchor'),item.get('designator'))
    if (not isinstance(word,(list,tuple)) or len(word)!=4 or any(
            type(v) not in (int,float) or not math.isfinite(v) for v in word)
            or word[2]<=word[0] or word[3]<=word[1]):return None
    limit=min(45,3*min(word[2]-word[0],word[3]-word[1]));choices=[]
    for model in models:
        box=model['body_bbox'];contacts=model.get('contacts',[])
        gap=math.hypot(max(0,word[0]-box[2],box[0]-word[2]),max(0,word[1]-box[3],box[1]-word[3]))
        if (gap>limit or model.get('orientation')!=item.get('orientation') or len(contacts)!=2
                or max(box[2]-box[0],box[3]-box[1])>120):continue
        # The reference must be outside the measured body, not printed in it.
        if min(word[2],box[2])>max(word[0],box[0]) and min(word[3],box[3])>max(word[1],box[1]):continue
        choices.append(model)
    return choices[0] if len(choices)==1 else None
