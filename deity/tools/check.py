"""silhouette overlap with the sheet art"""
import os,sys;ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';sys.path.insert(0,ROOT+'src')
import cv2,numpy as np,geo
P=geo.build();T=geo.build_tiny();c=lambda P:sum(len(f)-2 for p in P for f in p.f);print('tris',c(P),'tiny',c(T));print({p.name:c([p]) for p in P});o=[];geo.REAL=True
for n in geo.DRAWN:
    im=cv2.imread(geo.S+n+'.png',-1);m=im[...,3]>0;r=geo.sil(P,n);t=geo.sil(T,n);print(n,'IoU %.4f'%((r&m).sum()/(r|m).sum()),'tiny %.3f'%((t&m).sum()/(t|m).sum()))
    q=(im[...,:3]*.6+100).clip(0,255).astype(np.uint8);q[~m]=255;q[r&~m]=(255,0,0);q[m&~r]=(0,0,255)
    for p in P:
        if geo.inview(p,n):
            v=geo.coords(p,n)
            for f in p.f:cv2.polylines(q,[np.round(v[list(f)]*16).astype(np.int32)],True,(0,140,0),1,cv2.LINE_AA,4)
    o.append(q)
cv2.imwrite(geo.WORK+'sil.png',np.hstack(o))
