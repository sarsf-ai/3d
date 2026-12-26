"""sheet art above, renders (work/a.png, a1.png) below -> comparison.png"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';bg=np.array((228,240,244));a=cv2.imread(R+'work/a.png');b=cv2.imread(R+'work/a1.png');s=1000*1.2/572.5/1.344/1.5;SX=dict(front=(320,170,700),side=(1000,505,1600),back=(1685,1535,700));o=[]
for n,(cx,ox,w) in SX.items():
    q=cv2.imread(R+f'ref/{n}.png',-1);q=np.where(q[...,3:]>0,q[...,:3],bg).astype(np.uint8);M=np.float32([[s,0,w/2-(cx-ox)*1.344*s],[0,s,500+.62/1.5*1000-(968.5-370)*1.344*s]]);o.append(cv2.warpAffine(q,M,(w,1000),flags=cv2.INTER_AREA,borderValue=bg.tolist()))
a=cv2.resize(a,(1600,1000),interpolation=cv2.INTER_AREA);cv2.imwrite(R+'comparison.png',np.vstack([np.hstack(o),np.hstack([b[:,25:725],a,b[:,775:1475]])])[60:-40])
