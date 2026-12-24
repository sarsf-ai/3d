"""silhouette IoU of the mesh against the sheet art"""
import bpy,cv2,numpy as np,geo
K=1.344;S=geo.S
P=geo.build_hi();print('tris',sum(len(f)-2 for p in P for f in p.f)); 
for p in P: print(p.name,sum(len(f)-2 for f in p.f),end=' | ')
print();outs=[]
for n,(a,b,c,d) in {'front':(195,195,845,1040),'side':(885,195,1120,1040),'back':(1210,195,1865,1040)}.items():
    im=cv2.imread(S+n+'.png',-1);m=im[...,3]>0;r=geo.sil(P,n)
    r=r>0;print(n,'IoU %.4f'%((r&m).sum()/(r|m).sum()))
    o=im[...,:3].copy();o[~m]=255;o[r&~m]=(255,0,0);o[m&~r]=(0,0,255);outs.append(o)
cv2.imwrite(geo.WORK+'sil.png',np.hstack(outs))
