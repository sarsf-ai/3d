import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
import cv2,numpy as np,sys
S=ROOT+'work/'
i=[cv2.imread(S+x+'.png') for x in 'ab'];w=i[0].shape[1]//3
P=[]
for k,(n,cx) in enumerate((('front',518.8),('side',1000),('back',1539.3))):
    a=cv2.imread(ROOT+'ref/'+n+'.png',-1);bg=np.array((228,240,244));m=a[...,3:]>0;a=np.where(m,a[...,:3],bg).astype(np.uint8)
    s=1000/1.75*1.63/823.5/1.344; ox={'front':195,'side':885,'back':1210}[n]
    M=np.float32([[s,0,w/2-(cx-ox)*1.344*s],[0,s,500+.82/1.75*1000-(1030.5-195)*1.344*s]])
    P+= [cv2.warpAffine(a,M,(w,1000),flags=cv2.INTER_AREA,borderValue=bg.tolist()),i[0][:,k*w:(k+1)*w]]
    r=P[-1].astype(int);q=P[-2].astype(int);mm=(abs(q-bg).sum(-1)>30)|(abs(r-bg).sum(-1)>30);print(n,'mean abs colour diff in figure: %.1f/255'%abs(r-q)[mm].mean())
cv2.imwrite(S+'cmp.png',np.vstack([np.hstack(P[:2]+P[2:4]+P[4:])]))
