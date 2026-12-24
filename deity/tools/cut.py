"""python3 tools/cut.py SHEET.png CAPE_SHEET.png -> ref/*.png (RGBA cut-outs) and work/g_*.png (measuring grids)
The cape itself is masked out (it is not modelled). CAPE_SHEET is the earlier symmetric sheet: its side view is the only drawing of the beast half in profile."""
import os,sys,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';k=1.344;os.makedirs(R+'work',exist_ok=True);A=cv2.imread(sys.argv[1]);B=cv2.imread(sys.argv[2])
V={'front':(165,182,772,1028),'side':(862,182,1132,1028),'back':(1290,182,1896,1028),'staff':(1142,734,1360,1024),'sideL':(862,182,1132,1028)}
ST=[(402,566),(390,590),(376,620),(352,652),(331,685),(318,705),(306,740),(301,788)];OUT=[(356,546),(384,530),(379,560),(362,600),(341,625),(342,600)];MX=lambda q:[(939-x,y) for x,y in q]
NOCAPE=[('front',OUT),('front',MX(OUT)),('front',ST+[(295,908),(340,908),(379,872),(383,850),(382,800),(359,788),(367,760),(371,732),(374,700),(389,655),(393,645),(395,605),(402,585)]),
    ('front',MX(ST)+[(644,908),(599,908),(563,872),(567,850),(571,812),(583,795),(578,760),(575,715),(560,665),(547,645),(545,605),(543,590)]),('front',[(471,878),(508,838),(507,868),(490,880)]),
    ('side',[(947,497),(950,520),(949,570),(957,600),(954,650),(944,690),(938,740),(937,840),(938,866),(930,882),(880,908),(862,885),(885,700),(898,560),(906,523),(925,503),(937,490)])]
prev=[]
for n,(a,b,c,d) in V.items():
    im=B if n=='sideL' else A;q=im[int(b*k):int(d*k),int(a*k):int(c*k)].copy();h=cv2.cvtColor(q,cv2.COLOR_BGR2HSV).astype(int)
    bg=((h[...,2]>195)&(h[...,1]<48)).astype(np.uint8);p=np.pad(bg,1,constant_values=1);nl,l,st,_=cv2.connectedComponentsWithStats(p,connectivity=4);out=l==l[0,0]
    for i in range(1,nl):          # see-through gaps between antlers, halo and chains
        x,y,w,hh,ar=st[i];cx,cy=a+(x+w/2)/k,b+y/k
        if (n!='staff' and ar>50 and cy<329) or (n=='staff' and ar>400):out|=l==i
    m=(~out)[1:-1,1:-1].astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)))
    for w,x0,y0,x1,y1 in(('front',0,0,325,396),('back',0,728,1366,1200),('back',1866,940,9999,9999)):   # neighbours on the sheet
        if n==w:m[max(int((y0-b)*k),0):max(int((y1-b)*k),0),max(int((x0-a)*k),0):max(int((x1-a)*k),0)]=0
    for w,q_ in NOCAPE:
        if n[:4]==w[:4]:cv2.fillPoly(m,[np.round((np.array(q_,float)-(a,b))*k).astype(np.int32)],0)
    if n=='sideL':cv2.fillPoly(m,[np.round((np.array([(948,540),(1012,540),(1024,600),(1036,640),(1020,664),(990,664),(950,590)],float)-(a,b))*k).astype(np.int32)],0)   # cut-off arm
    nl,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);big=1+np.argmax(s[1:,4]);sat=h[...,1]
    keep=[i for i in range(1,nl) if i==big or (s[i,4]>60 and (b+s[i,1]/k<410 or n=='staff') and (n!='staff' or b+s[i,1]/k<800) and np.median(sat[l==i])  >70)];m=np.isin(l,keep).astype(np.uint8)
    cv2.imwrite(R+f'ref/{n}.png',np.dstack([q,m*255]));v=np.where(m[...,None]>0,q,(255,0,255)).astype(np.uint8);ys,xs=np.nonzero(m);print(n,'x %.1f-%.1f y %.1f-%.1f'%(a+xs.min()/k,a+xs.max()/k,b+ys.min()/k,b+ys.max()/k));prev.append(v)
H=max(p.shape[0] for p in prev);cv2.imwrite(R+'work/prev.png',np.hstack([cv2.copyMakeBorder(p,0,H-p.shape[0],0,8,0) for p in prev]))
def g(n,a,b,c,d,s,st=10,im=A):
    o=cv2.resize(im[int(b*k):int(d*k),int(a*k):int(c*k)],(int((c-a)*s),int((d-b)*s)),interpolation=cv2.INTER_CUBIC);ov=o.copy()
    for x in range((a//st+1)*st,c,st):
        X=int((x-a)*s);cv2.line(ov,(X,0),(X,9999),(255,0,0) if x%(5*st) else (0,0,255),1)
        if x%(2*st)==0:cv2.putText(ov,str(x),(X-12,12),0,.42,(0,0,220),1)
    for y in range((b//st+1)*st,d,st):
        Y=int((y-b)*s);cv2.line(ov,(0,Y),(9999,Y),(255,0,0) if y%(5*st) else (0,0,255),1);cv2.putText(ov,str(y),(0,Y+4),0,.42,(0,0,220),1)
    cv2.imwrite(R+f'work/g_{n}.png',cv2.addWeighted(o,.6,ov,.4,0))
for a in(('fhead',395,320,545,520,8),('shead',890,320,1130,520,8),('ftop',310,420,630,680,5),('stop',890,420,1110,680,5),('btop',1430,420,1755,680,5),('fskirt',255,560,685,910,4),('sskirt',862,560,1132,910,4),('bskirt',1385,560,1800,910,4),('legs',340,740,600,1028,5),('slegs',900,740,1060,1028,5),('blegs',1470,740,1720,1028,5),('armL',540,430,772,715,5),('armR',165,430,400,715,5)):g(*a)
