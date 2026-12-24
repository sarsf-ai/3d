"""sheet art next to renders (work/a.png) -> comparison.png"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';a=cv2.imread(R+'work/a.png');w=700;o=[];bg=np.array((226,240,244));s=1000/2.95*2.2/682./1.344
for k,(n,cx,ox) in enumerate((('front',469.5,165),('side',1010,862),('back',1593.5,1290))):
    q=cv2.imread(R+f'ref/{n}.png',-1);q=np.where(q[...,3:]>0,q[...,:3],bg).astype(np.uint8);M=np.float32([[s,0,w/2-(cx-ox)*1.344*s],[0,s,500+1.33/2.95*1000-(1019.5-182)*1.344*s]])
    o+=[cv2.warpAffine(q,M,(w,1000),flags=cv2.INTER_AREA,borderValue=bg.tolist()),a[:,k*w:(k+1)*w]]
cv2.imwrite(R+'comparison.png',np.vstack([np.hstack([o[0],o[2],o[4]]),np.hstack([o[1],o[3],o[5]])]))
