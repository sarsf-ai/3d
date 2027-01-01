"""sheet art next to renders (work/a.png) -> comparison.png"""
import os,sys,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';a=cv2.imread(R+('work/ha.png' if 'high' in sys.argv else 'work/a.png'));w=a.shape[1]//3;o=[];bg=np.array((226,240,244));s=1000/1.95*(1.78/538.5)/3
import sys;sys.path.insert(0,R+'src');import geo
for k,(n,cx) in enumerate((('front',geo.CX),('side',geo.SX),('back',geo.BX))):
    q=geo.ART[n];q=np.where(q[...,3:]>0,q[...,:3],bg).astype(np.uint8);ox,oy=geo.VO[n];M=np.float32([[s,0,w/2-(cx-ox)*3*s],[0,s,500+.9/1.95*1000-(geo.GY-oy)*3*s]])
    o+=[cv2.warpAffine(q,M,(w,1000),flags=cv2.INTER_AREA,borderValue=bg.tolist()),a[:1000,k*w:(k+1)*w]]
cv2.imwrite(R+('comparison_high.png' if 'high' in sys.argv else 'comparison.png'),np.vstack([np.hstack([o[0],o[2],o[4]]),np.hstack([o[1],o[3],o[5]])]))
