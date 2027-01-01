"""cuts the turnaround views out of ref/sheet.png -> ref/{front,side,back,items}.png (RGBA, 3 px per sheet px)"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';im=cv2.imread(R+'ref/sheet.png');K=3
V={'front':(155,142,600,695),'side':(590,142,765,695),'back':(865,142,1300,695),'shamshir':(797,468,884,660),'jambiya':(866,502,916,636),'dagger':(924,520,952,634)}
for n,(a,b,c,d) in V.items():
    q=cv2.resize(im[b:d,a:c],None,fx=K,fy=K,interpolation=cv2.INTER_LANCZOS4);h=cv2.cvtColor(cv2.GaussianBlur(q,(0,0),1),cv2.COLOR_BGR2HSV).astype(int)
    bg=((h[...,2]>168)&(h[...,1]<46)&(h[...,0]<45)).astype(np.uint8)
    _,l,s,_=cv2.connectedComponentsWithStats(bg,connectivity=4);big=np.isin(l,np.nonzero(s[:,4]>60)[0])&(bg>0);m=(~big).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9) if n in('front','side','back') else (3,3)))
    _,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    cv2.imwrite(R+f'ref/{n}.png',np.dstack([q,m*255]));ys,xs=np.nonzero(m);print(n,'x %.1f-%.1f y %.1f-%.1f'%(a+xs.min()/K,a+xs.max()/K,b+ys.min()/K,b+ys.max()/K))
    cv2.imwrite(R+f'work/c_{n}.png',np.where(m[...,None]>0,q,(0,255,0)).astype(np.uint8))
