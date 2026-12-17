"""Runtime shape-template proposals from source images; no case lookup."""
import hashlib
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .symbol_ink_candidates import propose_symbol_ink

def shape_hog(image):
    """Local unsigned-gradient descriptor; no optional OpenCV objdetect build."""
    gy,gx=np.gradient(image.astype(np.float32)/255)
    magnitude=np.hypot(gx,gy);bins=np.mod(np.arctan2(gy,gx),np.pi)*(9/np.pi)
    low=np.floor(bins).astype(int)%9;fraction=bins-np.floor(bins)
    yy,xx=np.indices(image.shape);hist=np.zeros((8,8,9),np.float32)
    np.add.at(hist,(yy//8,xx//8,low),magnitude*(1-fraction))
    np.add.at(hist,(yy//8,xx//8,(low+1)%9),magnitude*fraction)
    blocks=[]
    for y in range(7):
        for x in range(7):
            v=hist[y:y+2,x:x+2].reshape(-1).copy();v/=max(float(np.linalg.norm(v)),1e-6)
            v=np.minimum(v,.2);v/=max(float(np.linalg.norm(v)),1e-6);blocks.append(v)
    return np.concatenate(blocks)


def normalized_shape(rgb,box):
    height,width=rgb.shape[:2];a,b,c,d=box
    left,right=max(0,int(np.floor(a))),min(width,int(np.ceil(c)))
    top,bottom=max(0,int(np.floor(height-d))),min(height,int(np.ceil(height-b)))
    crop=rgb[top:bottom,left:right].astype(np.int16)
    if not crop.size:return None
    red=(crop[:,:,0]>crop[:,:,1]+25)&(crop[:,:,0]>crop[:,:,2]+25)&(crop[:,:,0]<240)
    ink=red if red.sum()>=3 else crop.max(2)<100
    yy,xx=np.nonzero(ink)
    if len(xx)<3:return None
    ink=ink[yy.min():yy.max()+1,xx.min():xx.max()+1].astype('uint8')*255
    scale=56/max(ink.shape);shape=cv2.resize(ink,(max(1,round(ink.shape[1]*scale)),max(1,round(ink.shape[0]*scale))),interpolation=cv2.INTER_NEAREST)
    result=np.zeros((64,64),np.uint8);y=(64-shape.shape[0])//2;x=(64-shape.shape[1])//2
    result[y:y+shape.shape[0],x:x+shape.shape[1]]=shape
    return result


class ShapeTemplateBank:
    def __init__(self,path,expected_sha256):
        path=Path(path)
        if not isinstance(expected_sha256,str) or len(expected_sha256)!=64 or hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:
            raise ValueError('Shape-template descriptor hash mismatch')
        with np.load(path,allow_pickle=False) as archive:
            vectors=archive['vectors'];labels=archive['labels']
        allowed={'bjt','box','c','d','esd','fuse','l','led','mosfet','r'}
        if (vectors.ndim!=2 or vectors.shape[1]!=1764 or not 2<=vectors.shape[0]<=10000
            or vectors.dtype!=np.float32 or not np.isfinite(vectors).all()
            or labels.ndim!=1 or len(labels)!=len(vectors) or labels.dtype.kind!='U'
            or not set(labels.tolist())<=allowed or len(set(labels.tolist()))<2):
            raise ValueError('Invalid bounded shape-template bank')
        if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4):
            raise ValueError('Shape-template vectors must have unit norm')
        self.vectors=vectors;self.classes=sorted(set(labels.tolist()))
        self.indices={c:np.flatnonzero(labels==c) for c in self.classes}

    def led_proposals(self,rgb):
        proposal=propose_symbol_ink(rgb);features=[];boxes=[];height=rgb.shape[0]
        for row in proposal['candidates']:
            a,b,c,d=row['bbox'];shape=normalized_shape(rgb,[a,height-d,c,height-b])
            if shape is None:continue
            v=shape_hog(shape);features.append(v/max(float(np.linalg.norm(v)),1e-12));boxes.append(row['bbox'])
        accepted=[]
        for start in range(0,len(features),64):
            similarity=np.stack(features[start:start+64])@self.vectors.T
            scores=np.column_stack([similarity[:,self.indices[c]].max(1) for c in self.classes])
            for i,values in enumerate(scores):
                order=np.argsort(values)[::-1];best,second=int(order[0]),int(order[1])
                score=float(values[best]);margin=score-float(values[second])
                if self.classes[best]=='led' and score>=.8 and margin>=.05:
                    accepted.append(dict(type='led',bbox=boxes[start+i],similarity=score,margin=margin))
        result=[]
        for row in sorted(accepted,key=lambda p:(-p['similarity'],-p['margin'],p['bbox'])):
            def iou(other):
                a,b=row['bbox'],other['bbox'];intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                return intersection/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)
            if not any(iou(p)>.5 for p in result):result.append(row)
        return result


@lru_cache(maxsize=2)
def load_shape_bank(path,expected_sha256):
    return ShapeTemplateBank(path,expected_sha256)
