import os,sys
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../'
import cv2,numpy as np
im=cv2.imread(os.path.abspath(sys.argv[1]));os.makedirs(ROOT+'work',exist_ok=True);os.chdir(ROOT+'work');k=1.344
f=im[int(200*k):int(340*k),int(460*k):int(580*k)];d=im[int(95*k):int(308*k),int(205*k):int(375*k)]
A=cv2.resize(f,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC);g=lambda x:cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(0,0),2).astype(np.float32)
# front crop px -> detail crop px
s=1.39;W=np.float32([[s,0,(290.5-205)*k-s*(518.8-460)*k],[0,s,(210-95)*k-s*(281-200)*k]])
cc,W=cv2.findTransformECC(g(f),g(d),W,cv2.MOTION_AFFINE,(3,300,1e-6),None,5);print(cc,W)
np.save('reg.npy',W)
# head detail resampled to sheet-front coordinates, 10 px per unit, window x 463..575 y 203..340
S=10;M=np.array([[k/S*1,0,(463*k-int(460*k))],[0,k/S,(203*k-int(200*k))],[0,0,1]]);T=np.vstack([W,[0,0,1]])@M
o=cv2.warpAffine(d,T[:2].astype(np.float32),(1120,1370),flags=cv2.INTER_LANCZOS4|cv2.WARP_INVERSE_MAP,borderValue=(228,240,244));cv2.imwrite('headhi.png',o)
def grid(o,x0,y0,x1,y1,z,n,st=2):
    c=cv2.resize(o[(y0-203)*S:(y1-203)*S,(x0-463)*S:(x1-463)*S],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC);v=c.copy();q=S*z
    for x in range(x0,x1,st):cv2.line(v,(int((x-x0)*q),0),(int((x-x0)*q),9999),(0,0,255) if x%10==0 else (255,0,0),1);x%(2*st) or cv2.putText(v,str(x),(int((x-x0)*q),12),0,.42,(0,0,160),1)
    for y in range(y0,y1,st):cv2.line(v,(0,int((y-y0)*q)),(9999,int((y-y0)*q)),(0,0,255) if y%10==0 else (255,0,0),1);cv2.putText(v,str(y),(0,int((y-y0)*q)+4),0,.42,(0,0,160),1)
    cv2.imwrite(n,cv2.addWeighted(c,.72,v,.28,0))
grid(o,464,204,574,338,1.1,'h1.png',5);grid(o,482,262,518,292,4,'h2.png');grid(o,520,262,556,292,4,'h3.png');grid(o,500,296,538,336,3.2,'h4.png')
