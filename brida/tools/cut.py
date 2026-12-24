import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
import cv2,numpy as np
im=cv2.imread(os.path.abspath(sys.argv[1]));os.makedirs(ROOT+'work',exist_ok=True);os.chdir(ROOT+'work')   # argv[1]: the full model sheet; output lands in work/, copy to ref/
k=1.344
V={'front':(195,195,845,1040),'side':(885,195,1120,1040),'back':(1210,195,1865,1040),'mug':(1150,765,1284,940),'pouch':(1284,800,1392,932),'head':(205,95,372,308)}
for n,(a,b,c,d) in V.items():
    c0=im[int(b*k):int(d*k),int(a*k):int(c*k)].copy()
    h,w=c0.shape[:2]
    # wall = dark outline or strong edge; bg = light cream/grey reachable from the border
    hsv=cv2.cvtColor(c0,cv2.COLOR_BGR2HSV); 
    bg=((hsv[...,2]>165)&(hsv[...,1]<40)).astype(np.uint8)
    p=np.pad(bg,1,constant_values=1); nl,l=cv2.connectedComponents(p,connectivity=4)
    m=(l!=l[0,0])[1:-1,1:-1].astype(np.uint8)
    nn,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    cv2.imwrite(n+'.png',np.dstack([c0,m*255])); cv2.imwrite(n+'_prev.png',np.where(m[...,None]>0,c0,(255,0,255)).astype(np.uint8)); print(n,c0.shape,m.mean())
P=[cv2.imread(n+'_prev.png') for n in V];H=max(p.shape[0] for p in P)
cv2.imwrite('prev.png',np.hstack([cv2.copyMakeBorder(p,0,H-p.shape[0],0,8,0) for p in P]))
