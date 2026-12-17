"""Image-only filled port faces, direction and continuous conductor contact."""
import cv2
import numpy as np
from .segment import ink_mask


def observe_filled_port_faces(rgb,conductor_mask,*,max_faces=128):
    raw=ink_mask(rgb).astype(bool);mask=np.asarray(conductor_mask)
    if mask.shape!=raw.shape or not np.isin(mask,[0,1]).all() or (mask.astype(bool)&~raw).any():
        raise ValueError('Conductor mask must be an observed binary ink subset')
    if type(max_faces) is not int or not 1<=max_faces<=256:raise ValueError('Invalid face budget')
    mask=mask.astype(bool);p=rgb.astype(np.int16)
    fill=(p[:,:,0]>220)&(p[:,:,1]>220)&(p[:,:,2]<200)&(abs(p[:,:,0]-p[:,:,1])<15)
    contours,_=cv2.findContours(fill.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[];rejected=[]
    for contour in contours:
        a,b,w,h=cv2.boundingRect(contour)
        if not 6<=min(w,h)<=64 or not 3<=max(w,h)/min(w,h)<=30:continue
        hull=cv2.convexHull(contour)
        if cv2.contourArea(contour)<.9*cv2.contourArea(hull):continue
        poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)[:,0,:]
        if len(poly) not in (5,6):continue
        candidates.append(dict(bbox=[a,b,a+w,b+h],vertices=poly.tolist()))
    if len(candidates)>max_faces:return dict(candidates=len(candidates),observations=[],rejected=[],budget_exceeded=True)
    observations=[]
    for row in candidates:
        a,b,c,d=row['bbox'];vertical=d-b>c-a;contacts=[]
        for side,delta,edge,mid in ((('top',(0,-1),b,(a+c-1)/2),('bottom',(0,1),d-1,(a+c-1)/2)) if vertical else
                                    (('left',(-1,0),a,(b+d-1)/2),('right',(1,0),c-1,(b+d-1)/2))):
            for axis in sorted({int(np.floor(mid)),int(np.ceil(mid))}):
                origin=(axis,edge) if vertical else (edge,axis)
                for distance in range(1,4):
                    x,y=[origin[i]+delta[i]*distance for i in (0,1)]
                    if not 0<=x<raw.shape[1] or not 0<=y<raw.shape[0]:break
                    if not raw[y,x]:break  # Never search beyond a white gap.
                    if not mask[y,x]:continue
                    route=[(x+delta[0]*k,y+delta[1]*k) for k in range(9)]
                    if all(0<=xx<raw.shape[1] and 0<=yy<raw.shape[0] and mask[yy,xx] for xx,yy in route):
                        contacts.append(dict(side=side,point=[x,y],direction=list(delta)))
                    break
        sides={r['side'] for r in contacts}
        if len(sides)!=1:
            rejected.append(dict(row,reason='nonunique_or_unobserved_contact'));continue
        side=contacts[0]['side'];axis=1 if vertical else 0;sign=-1 if side in ('left','top') else 1
        poly=np.array(row['vertices']);along=poly[:,axis]*sign;across=poly[:,1-axis];extent=float(np.ptp(across))
        near=float(np.ptp(across[along>=along.max()-1]));far=float(np.ptp(across[along<=along.min()+1]))
        pointed=lambda span:span<=max(2,.25*extent)
        flat=lambda span:span>=.6*extent
        kind=('net_input' if pointed(near) and flat(far) else 'net_output' if flat(near) and pointed(far) else
              'net_bidirection' if pointed(near) and pointed(far) else None)
        if kind is None:rejected.append(dict(row,reason='ambiguous_end_shapes'));continue
        point=np.median([r['point'] for r in contacts],axis=0).tolist()
        observations.append(dict(row,type=kind,contact=dict(side=side,point=point),contact_paths=contacts))
    return dict(candidates=len(candidates),observations=observations,rejected=rejected,budget_exceeded=False)


def observe_filled_ports(rgb,conductor_mask,recognize,*,max_faces=128):
    """Compose observations; unresolved captions never create named ports."""
    from .interior_port_text import read_port_caption
    geometry=observe_filled_port_faces(rgb,conductor_mask,max_faces=max_faces)
    proposals=[];unresolved=[]
    for face in geometry['observations']:
        caption=read_port_caption(rgb,face['bbox'],recognize)
        row=dict(face,caption=caption)
        if caption['label'] is None:unresolved.append(row)
        else:proposals.append(dict(row,label=caption['label']))
    return dict(geometry=geometry,proposals=proposals,unresolved=unresolved,
                aliases_merged=False,network_mutation_authorized=False)
