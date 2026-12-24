"""python3 tools/cut.py SHEET.png -> ref/*.png (RGBA cut-outs) and work/g_*.png (measuring grids)"""
import os,sys,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';im=cv2.imread(sys.argv[1]);k=1.344;os.makedirs(R+'work',exist_ok=True)
V={'front':(155,222,845,1028),'side':(910,222,1115,1028),'back':(1245,222,1940,1028),'pouch':(1203,900,1298,1005),'canteen':(1299,890,1386,1005),'head':(170,190,338,384)}
prev=[]
for n,(a,b,c,d) in V.items():
    q=im[int(b*k):int(d*k),int(a*k):int(c*k)].copy();h=cv2.cvtColor(q,cv2.COLOR_BGR2HSV).astype(int)
    bg=((h[...,2]>195)&(h[...,1]<48)).astype(np.uint8);p=np.pad(bg,1,constant_values=1);_,l=cv2.connectedComponents(p,connectivity=4)
    m=(l!=l[0,0])[1:-1,1:-1].astype(np.uint8)
    if n=='keys': m=1-bg
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)))
    _,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    cv2.imwrite(R+f'ref/{n}.png',np.dstack([q,m*255]));v=np.where(m[...,None]>0,q,(255,0,255)).astype(np.uint8);ys,xs=np.nonzero(m);print(n,'x %.1f-%.1f y %.1f-%.1f'%(a+xs.min()/k,a+xs.max()/k,b+ys.min()/k,b+ys.max()/k));prev.append(v)
H=max(p.shape[0] for p in prev);cv2.imwrite(R+'work/prev.png',np.hstack([cv2.copyMakeBorder(p,0,H-p.shape[0],0,8,0) for p in prev]))
def g(n,a,b,c,d,s,st=10):
    o=cv2.resize(im[int(b*k):int(d*k),int(a*k):int(c*k)],(int((c-a)*s),int((d-b)*s)),interpolation=cv2.INTER_CUBIC);ov=o.copy()
    for x in range((a//st+1)*st,c,st):
        X=int((x-a)*s);cv2.line(ov,(X,0),(X,9999),(255,0,0) if x%(5*st) else (0,0,255),1)
        if x%(2*st)==0:cv2.putText(ov,str(x),(X-12,12),0,.42,(0,0,220),1)
    for y in range((b//st+1)*st,d,st):
        Y=int((y-b)*s);cv2.line(ov,(0,Y),(9999,Y),(255,0,0) if y%(5*st) else (0,0,255),1);cv2.putText(ov,str(y),(0,Y+4),0,.42,(0,0,220),1)
    cv2.imwrite(R+f'work/g_{n}.png',cv2.addWeighted(o,.6,ov,.4,0))
for a in(('fhead',430,222,572,400,8),('shead',920,222,1115,400,7),('bhead',1500,222,1700,420,6),('ftop',360,345,650,600,4.8),('stop',910,345,1115,600,4.8),('back',1450,345,1730,600,4.8),('fskirt',360,550,645,860,4.4),('sskirt',910,550,1115,860,4.4),('bskirt',1455,550,1730,860,4.4),('legs',360,780,640,1028,4.8),('slegs',920,780,1105,1028,4.8),('arm',600,370,845,660,5),('items',1195,885,1395,1010,7)):g(*a)
