"""sheet art next to renders (work/a.png) -> comparison.png"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';a=cv2.imread(R+'work/a.png');w=700;o=[];bg=np.array((226,240,244));s=1000/1.95*1.78/824.5/1.344
for k,(n,cx,ox) in enumerate((('front',518.5,190),('side',1000,910),('back',1540,1210))):
    q=cv2.imread(R+f'ref/{n}.png',-1);q=np.where(q[...,3:]>0,q[...,:3],bg).astype(np.uint8);M=np.float32([[s,0,w/2-(cx-ox)*1.344*s],[0,s,500+.88/1.95*1000-(1031-195)*1.344*s]])
    o+=[cv2.warpAffine(q,M,(w,1000),flags=cv2.INTER_AREA,borderValue=bg.tolist()),a[:,k*w:(k+1)*w]]
cv2.imwrite(R+'comparison.png',np.vstack([np.hstack([o[0],o[2],o[4]]),np.hstack([o[1],o[3],o[5]])]))
