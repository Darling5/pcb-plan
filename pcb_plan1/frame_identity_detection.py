"""Observe frame-edge captions before assigning reference/model semantics.

Only source frame geometry chooses the views. No labels, model dictionary,
prediction identity or expected answers enter this detector.
"""
import hashlib
import math
import cv2


def detect_frame_identity_words(rgb, inventory, reader, *, max_views=64):
    if type(max_views) is not int or not 2 <= max_views <= 256:
        raise ValueError('Bounded frame identity detector views required')
    report = dict(words=[], views=0, deferred=[], rejected=[], electrical_changes=False)
    if not callable(reader):
        return report
    height, width = rgb.shape[:2]
    tiles = []
    for index, body in enumerate(inventory['bodies']):
        pitches = [b['pitch'] for b in body['banks'] if b['regular'] and b['pitch']]
        if not pitches:
            continue
        pitch = min(pitches)
        a, b, c, d = body['bbox']
        for side, top, bottom in [('top', b-3*pitch, b+.5*pitch),
                                  ('bottom', d-.5*pitch, d+3*pitch)]:
            if 2*(len(tiles)+1) > max_views:
                report['deferred'].append(dict(body_index=index, side=side))
                continue
            box = [max(0, math.floor(a-pitch)), max(0, math.floor(top)),
                   min(width, math.ceil(c+pitch)), min(height, math.ceil(bottom))]
            x, y, z, v = box
            if z-x < 4 or v-y < 4:
                continue
            raw = rgb[y:v, x:z]
            tiles.append(dict(body_index=index, side=side, bounds=box,
                              source_crop_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    for tile in tiles:
        x, y, z, v = tile['bounds']
        raw = rgb[y:v, x:z]
        pools = []
        try:
            for mode in [cv2.INTER_CUBIC, cv2.INTER_NEAREST]:
                words = reader(cv2.resize(raw, None, fx=4, fy=4, interpolation=mode))
                report['views'] += 1
                if not isinstance(words, list):
                    raise ValueError('Detector word list required')
                pool = []
                for word in words:
                    text, score, box = word.get('text'), word.get('score'), word.get('bbox')
                    if not isinstance(text, str) or not text.strip() or type(score) not in (int, float) or not .99 <= score <= 1:
                        continue
                    if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(n) not in (int, float) or not math.isfinite(n) for n in box):
                        continue
                    a, b, c, d = [n/4 for n in box]
                    if not 1 < a < c < z-x-1 or not 1 < b < d < v-y-1:
                        continue
                    pool.append(dict(text=text.strip(), score=score, bbox=[x+a,y+b,x+c,y+d]))
                pools.append(pool)
        except (TypeError, ValueError, RuntimeError) as error:
            report['rejected'].append(dict(tile=tile, reason='reader_failure', error_type=type(error).__name__))
            continue
        for first in pools[0]:
            def nearby(word, other):
                return word['text'] == other['text'] and max(abs(a-b) for a,b in zip(word['bbox'],other['bbox'])) <= 2
            matches = [w for w in pools[1] if nearby(first,w)]
            if len(matches) != 1 or sum(nearby(w,matches[0]) for w in pools[0]) != 1:
                continue
            if any(nearby(first,w) for w in report['words']):
                continue
            report['words'].append(dict(first, complete=True, second_reading=matches[0],
                frame_caption_detection=dict(tile, two_view_detection=True,
                    crop_boundary_clear=True, source_pixels_modified=False)))
    return report
