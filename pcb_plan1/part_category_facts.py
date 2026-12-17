"""Bounded exact model/category facts, without schematic or coordinate fields."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

CATEGORIES={'box','esd','mosfet','bjt','led','fuse','r','c','l','d'}
FIELDS={'model','category','manufacturer','sources','checked_utc'}


def model_key(text):
    if not isinstance(text,str):return None
    text=text.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+/\-]{3,63}',text) or not any(c.isdigit() for c in text):return None
    return text.upper()


def anchored_model_evidence(source_word,readings,facts):
    """Resolve one confusable alternative using two existing exact readings.

    The returned readings are the original-colour crop and original detector,
    not a corrected/renormalized monochrome reading. Nothing is looked up by
    image identity and no unobserved model spelling is constructed.
    """
    import math
    if not isinstance(readings,list) or len(readings)!=2:return None
    colour,mono=readings;original=model_key(source_word.get('text'))
    def strong(row,threshold):
        return (isinstance(row,dict) and type(row.get('score')) in (int,float)
                and math.isfinite(row['score']) and threshold<=row['score']<=1
                and model_key(row.get('text')) is not None)
    if original not in facts or not strong(source_word,.99) or not strong(colour,.99) or not strong(mono,.9):return None
    if model_key(colour['text'])!=original:return None
    alternative=model_key(mono['text'])
    if alternative in facts or len(alternative)!=len(original):return None
    changes=[(a,b) for a,b in zip(original,alternative) if a!=b]
    confusable=[{'S','5'},{'O','0'},{'I','1'},{'B','8'}]
    if len(changes)!=1 or not any(set(changes[0])<=group for group in confusable):return None
    return dict(selected=[dict(text=colour['text'],score=colour['score'],observation_kind='original_colour_crop'),
                          dict(text=source_word['text'],score=source_word['score'],observation_kind='original_detector')],
                alternative=dict(mono),basis='exact_manufacturer_model_with_detector_and_original_colour_agreement')


def load_category_facts(path,expected_sha256):
    path=Path(path);data=path.read_bytes()
    if not isinstance(expected_sha256,str) or hashlib.sha256(data).hexdigest()!=expected_sha256:
        raise ValueError('Part-category fact hash mismatch')
    doc=json.loads(data)
    if doc.get('schema')!='source-part-categories-v1' or set(doc)-{'schema','scope','facts'}:
        raise ValueError('Unsupported category fact schema')
    rows=doc.get('facts')
    if not isinstance(rows,list) or not 1<=len(rows)<=10000:raise ValueError('Bounded category facts required')
    facts={}
    for row in rows:
        if not isinstance(row,dict) or set(row)!=FIELDS:raise ValueError('Only model/category provenance fields allowed')
        key=model_key(row.get('model'));sources=row.get('sources')
        if key is None or key in facts or row.get('category') not in CATEGORIES:
            raise ValueError('Unique supported model categories required')
        if not isinstance(row.get('manufacturer'),str) or not row['manufacturer'].strip():raise ValueError('Manufacturer required')
        if not isinstance(row.get('checked_utc'),str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',row['checked_utc']):raise ValueError('Fact review date required')
        if not isinstance(sources,list) or not 1<=len(sources)<=8:raise ValueError('Fact provenance required')
        for source in sources:
            if not isinstance(source,str) or len(source)>2048 or urlparse(source).scheme!='https' or not urlparse(source).hostname:
                raise ValueError('HTTPS provenance URL required')
        facts[key]=dict(row)
    return facts
