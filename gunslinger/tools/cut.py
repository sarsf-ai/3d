"""python3 tools/cut.py -> ref/*.png (RGBA cut-outs of both sheets) and work/g_*.png (measuring grids). Coordinates: 2000px-wide sheet"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';A=cv2.imread(R+'ref/sheet_apose.png');B=cv2.imread(R+'ref/sheet_pose.png');k=1.344;os.makedirs(R+'work',exist_ok=True)
V={'front':(A,185,222,815,1003),'side':(A,912,222,1118,1003),'back':(A,1268,222,1898,1003),'gun':(A,1158,760,1376,876),'bust':(B,190,215,855,1000),'pose':(B,1285,222,1582,1003)}
prev=[]
for n,(im,a,b,c,d) in V.items():
    q=im[int(b*k):int(d*k),int(a*k):int(c*k)].copy();h=cv2.cvtColor(q,cv2.COLOR_BGR2HSV).astype(int)
    bg=((h[...,2]>178)&(h[...,1]<48)).astype(np.uint8);p=np.pad(bg,1,constant_values=1);_,l=cv2.connectedComponents(p,connectivity=4)
    m=(l!=l[0,0])[1:-1,1:-1].astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)))
    _,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    cv2.imwrite(R+f'ref/{n}.png',np.dstack([q,m*255]));v=np.where(m[...,None]>0,q,(255,0,255)).astype(np.uint8);ys,xs=np.nonzero(m);print(n,'x %.1f-%.1f y %.1f-%.1f'%(a+xs.min()/k,a+xs.max()/k,b+ys.min()/k,b+ys.max()/k));prev.append(v)
H=max(p.shape[0] for p in prev);cv2.imwrite(R+'work/prev.png',np.hstack([cv2.copyMakeBorder(p,0,H-p.shape[0],0,8,0) for p in prev]))
def g(n,im,a,b,c,d,s,st=10):
    o=cv2.resize(im[int(b*k):int(d*k),int(a*k):int(c*k)],(int((c-a)*s),int((d-b)*s)),interpolation=cv2.INTER_CUBIC);ov=o.copy()
    for x in range((a//st+1)*st,c,st):
        X=int((x-a)*s);cv2.line(ov,(X,0),(X,9999),(255,0,0) if x%(5*st) else (0,0,255),1)
        if x%(2*st)==0:cv2.putText(ov,str(x),(X-12,12),0,.42,(0,0,220),1)
    for y in range((b//st+1)*st,d,st):
        Y=int((y-b)*s);cv2.line(ov,(0,Y),(9999,Y),(255,0,0) if y%(5*st) else (0,0,255),1);cv2.putText(ov,str(y),(0,Y+4),0,.42,(0,0,220),1)
    cv2.imwrite(R+f'work/g_{n}.png',cv2.addWeighted(o,.65,ov,.35,0))
if __name__=='__main__':
    for a in(('fhead',A,410,222,590,390,8),('shead',A,920,222,1120,390,7),('bhead',A,1490,222,1680,390,6),('ftop',A,330,335,680,600,4),('stop',A,910,335,1115,600,5),('back',A,1405,335,1760,600,4),('fhip',A,365,560,635,860,4.5),('ship',A,930,560,1110,860,4.5),('bhip',A,1450,560,1720,860,4.5),('legs',A,370,820,630,1003,5),('slegs',A,925,820,1105,1003,5.5),('blegs',A,1460,820,1700,1003,5),('arm',A,590,430,815,640,5),('gun',A,1155,760,1378,880,6),('bust',B,190,215,860,1000,1.9,20),('pose',B,1290,300,1580,620,4)):g(*a)
