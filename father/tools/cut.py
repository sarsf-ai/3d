"""python3 tools/cut.py SHEET.png -> ref/*.png (RGBA cut-outs) and work/g_*.png (measuring grids)"""
import os,sys,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';im=cv2.imread(sys.argv[1]);k=1.344;os.makedirs(R+'work',exist_ok=True)
V={'front':(190,195,850,1040),'side':(910,195,1100,1040),'back':(1210,195,1870,1040),'tankard':(1148,762,1292,915),'keys':(1290,778,1394,912),'head':(205,85,372,318)}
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
for a in(('fhead',450,195,585,370,8),('shead',930,195,1085,370,7),('ftop',400,320,740,600,4.4),('stop',905,320,1100,620,4.4),('fskirt',385,530,650,800,4.6),('sskirt',910,530,1100,800,4.6),('legs',410,770,630,1040,4.6),('slegs',930,770,1090,1040,4.6),('arm',600,340,850,600,5),('back',1410,195,1670,560,4),('back2',1410,520,1670,800,4.6),('items',1145,755,1400,920,6)):g(*a)
