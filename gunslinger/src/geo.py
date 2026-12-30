"""Veteran gunslinger - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = his left | y: sheet Y (down, ground=998.5) | d: depth, + = forward (side-view X - 1018)
Views: front/side/back = A-pose sheet, bust = close-up of the pose sheet (face, hat, collar), hand = same picture (right fist), gun = item art"""
import os,cv2,numpy as np,rig,art
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=1.344;CX=501.;BX=1583.;SX=1018.;GY=998.5
VO={'front':(185,222),'side':(912,222),'back':(1268,222),'bust':(190,215),'hand':(190,215),'gun':(1158,760),'pose':(art.X0-art.PX,222)}
KV={n:art.KP if n=='pose' else K for n in VO}
def poly(m,n,q):cv2.fillPoly(m,[np.round((np.array(q,float)-VO[n])*K).astype(np.int32)],1);return m
def load():
    A={}
    for n in VO:
        im=cv2.imread(S+{'hand':'bust','pose':'art'}.get(n,n)+'.png',-1);A[n]=[im[...,:3].copy(),im[...,3]>0]
    # the bandolier of the first sheet is not worn in the pose: shirt from the other half instead
    im,m=A['front'];z=poly(np.zeros(m.shape,np.uint8),'front',[(522,508),(556,496),(606,512),(596,546),(580,546)])>0;h,w=m.shape
    xs=np.clip((2*(CX-VO['front'][0])*K-np.arange(w)).round().astype(int),0,w-1);im[z]=im[:,xs][z]
    # neckerchief of the first sheet: the V folds of the poncho carried on under it
    yy,xx=np.mgrid[:h,:w];z=poly(np.zeros(m.shape,np.uint8),'front',[(486,380),(516,380),(516,431),(486,431)])>0;c=(CX-1-VO['front'][0])*K;s_=np.where(xx>=c,1,-1);u_=abs(xx-c);E_=15*K
    im[z]=im[np.clip(yy-(.5*(2*E_-2*u_)).round().astype(int),0,h-1),np.clip((c+s_*(2*E_-u_)).round().astype(int),0,w-1)][z]
    # drawn on top of something else: hidden from the parts below
    for n,q in(('side',[(938,475),(941,425),(954,401),(983,392),(1005,400),(1049,455),(1042,468),(1000,482),(978,480),(952,472)]),('side',[(980,580),(1000,582),(1026,606),(1044,610),(1046,633),(1024,630),(1006,645),(1003,622),(980,614)]),('back',[(1696,419),(1700,421),(1764,370),(1758,364)])):
        z=poly(np.zeros(A[n][1].shape,np.uint8),n,q)>0;A[n].append(z) if len(A[n])<3 else A[n].__setitem__(2,A[n][2]|z)
    for n in A:
        if len(A[n])<3:A[n].append(np.zeros(A[n][1].shape,bool))
    return A
ART=load()
# front face only up to the line in front of the sideburns; the side view takes over there
_z=np.ones(ART['pose'][1].shape,np.uint8);_h=[(272,32),(299,32.5),(330,32.5),(338,31),(343,29),(350,23),(362,14)]
cv2.fillPoly(_z,[np.round((np.array([(x*s,y) for s,Q in((1,_h),(-1,_h[::-1])) for y,x in Q],float)-VO['pose'])*art.KP).astype(np.int32)],0);HEADEX=_z>0
class Part:
    def __init__(s,name,views=dict(pose=2.6,side=1,back=1),kind='closed'):
        s.name=name;s.v=[];s.f=[];s.views=dict(views);s.kind=kind;s.q=[];s.a=None;s.x=None;s.w=None      # q: own picture coordinates (hand, gun); a: A-pose shape for the turnaround art; x: base-pose shape; w: weights
    def add(s,x,y,d,q=(0,0)):s.v.append((float(x),float(y),float(d)));s.q.append(q);return len(s.v)-1
    def loft(s,A,B,closed=True):
        n=len(A)
        for i in range(n if closed else n-1):j=(i+1)%n;s.f.append((A[i],A[j],B[j],B[i]))
    def lofts(s,R,closed=True):
        for a,b in zip(R,R[1:]):s.loft(a,b,closed)
    def fan(s,c,R):
        for i in range(len(R)):s.f.append((c,R[i],R[(i+1)%len(R)]))
    def cap(s,R):c=np.mean([s.v[i] for i in R],0);s.fan(s.add(*c,tuple(np.mean([s.q[i] for i in R],0))),R)
    def mirror(s,name):
        m=Part(name,s.views,s.kind);m.v=[(-x,y,d) for x,y,d in s.v];m.q=list(s.q);m.f=[tuple(reversed(f)) for f in s.f];return m
def spow(v,p):return np.sign(v)*abs(v)**p if abs(v)>1e-9 else 0.
def sect(angs,w,db,df,dw,p,ys):
    """super-elliptic cross-section, angle 0 = front; ys=(back,side,front) heights"""
    o=[]
    for a in angs:
        k=spow(cos(a),2/p);o.append((w*spow(sin(a),2/p),ys[1]+(ys[2]-ys[1])*max(k,0)**1.5+(ys[0]-ys[1])*max(-k,0)**1.5,dw+(df-dw)*k if k>=0 else dw+(dw-db)*k))
    return o
def around(half):return [deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
X=lambda v:v-SX
HD=dict(pose=1.6,side=1,back=1)
# fist and revolver are drawn in the pose picture; this places them at the end of the A-pose arm
WB=np.array((547.,815.));WA=np.array((-254.,561.));_u=np.array((.917,-.398));_a=np.array((-.747,.665))
_c=_u@_a;_s=_u[0]*_a[1]-_u[1]*_a[0];HR=np.array(((_c,-_s),(_s,_c)))
def hand3(bx,by,w):p=WA+HR@((np.array((bx,by))-WB)/2.36);return p[0],p[1],-18+w
def build0():
    P=[]
    # ------------------------------------------------------------ HEAD
    h=Part('head',dict(pose=2.5,side=1,back=1));ang=around([0,8,19,33,50,70,95,125,153]);rg=[]
    R=[(280,281,281,33,0,40,40,-42),(287,287,288,33.5,0,49.5,49.5,-47),(293,293,293,33.5,0,52,51,-48),(299,298,299,33.5,0,46.5,50,-49),(303,302,303,33.5,0,46.5,52,-49),(311,309,311,33.5,0,48,55.5,-49),(319,315,319,33.3,0,49,59,-48),(325,320,325.5,33,1,49,51,-47),
       (331,325,332,32.6,2,50,51.5,-45),(336,329,337,32,3,47,47.5,-42),(341,333,343,30.5,5,46.5,47.5,-36),(346,337,351,27,8,48,49,-26),(350,341,357,20.5,13,45.5,46,-12),(352,345,362,12,20,38,38,2)]
    for k,(yb,ys,yf,w,dw,df,dc,db) in enumerate(R):
        r=[]
        for x,y,d in sect(ang,w,db,df,dw,2.12,(yb,ys,yf)):
            if d>10:
                d+=(dc-df)*np.exp(-(x/(4.6 if k<5 else 7.5))**2)
                if k in(3,4):d-=2.6*np.exp(-((abs(x)-16.5)/7)**2)       # eye sockets
                if k in(5,6):d-=2.0*np.exp(-((abs(x)-25)/8)**2)         # hollow cheeks
            r.append(h.add(x,y,d))
        rg.append(r)
    h.cap(rg[0]);h.lofts(rg);h.cap(rg[-1]);P.append(h)
    e=Part('ear_L',dict(pose=1,side=1.6,back=.6));r=[]
    O=[(1004,293.5),(1011,296),(1016,304),(1016,313),(1012,322),(1006,320),(1000,311),(997,302),(998.5,296)]
    for f,x0,s in((1,30.5,0),(1,45.5,.8),(.62,43.5,1.1)):
        c=np.array((1007.,307.));r.append([e.add(x0+(c[0]-q[0])*.13*s+(-3.5 if q[1]>312 else 0),c[1]+(q[1]-c[1])*f,X(c[0]+(q[0]-c[0])*f)) for q in O])
    e.lofts(r);c_=e.add(40,307,X(1007));e.fan(c_,r[-1]);P+=[e,e.mirror('ear_R')]
    hr=Part('hair',dict(pose=1,side=1.2,back=1.5),'shell');A=[deg(a) for a in(97,108,120,133,146,160,173)];A=A+[2*pi-a for a in A[::-1]];rows=[]
    for yy,w,db in((283,41,-46),(296,46.5,-51),(312,46.5,-51)):rows.append([hr.add(x,y,d) for x,y,d in sect(A,w,db,50,0,2.15,(yy,yy,yy))])
    zz=(309,327,322,336,329,340,333);rows.append([hr.add(x*(1.02 if i%2 else .97),zz[min(i,13-i)],d*.96) for i,(x,_,d) in enumerate(sect(A,45.5,-49,50,0,2.15,(0,0,0)))])
    hr.lofts(rows,False);P.append(hr)
    s=Part('lock_L',dict(pose=1,side=1));O=[(40,297),(46,299),(48.5,308),(45.3,309),(44,313),(43.3,321),(41.3,320),(42.5,328),(39.3,327.5),(37.7,336.5),(34.5,332),(35,318)];r=[[s.add(*q,d) for q in O] for d in(-23,-17)];s.loft(*r);s.cap(r[0]);s.cap(r[1]);P+=[s,s.mirror('lock_R')]
    s=Part('burn_L',dict(pose=1,side=1));r=[[s.add(x*k,y+(1.5 if x>38 else 0),d) for x,d in((31.5,15),(38,7),(44.5,-5),(44,-13),(31,-13))] for y,k in((281,.95),(289,1),(297.5,1))]      # hair above the ears
    s.lofts(r);s.cap(r[0]);s.cap(r[-1]);P+=[s,s.mirror('burn_R')]      # loose strands behind the ears
    # ------------------------------------------------------------ HAT
    t=Part('hat',dict(pose=2.5,side=1,back=1));A=around([0,17,36,58,82,108,133,157]);r=[]
    for yb,ys,yf,w,db,df in((282,281,282,41.5,-48,51),(266,266,264.5,39.7,-46.5,50),(252,249,249,36.3,-44,46),(241,236,234.5,32.8,-42,41)):r.append([t.add(*q) for q in sect(A,w,db,df,1,2.25,(yb,ys,yf))])
    r.append([t.add(x,y+(1.6 if abs(x)<4 else 0)-(1.2 if 12<abs(x)<24 else 0),d) for x,y,d in sect(A,20,-32,33,1,2.25,(236.5,228.6,229.8))]);t.lofts(r)
    m=[t.add(0,y,d) for y,d in((233.5,24),(234,4),(238,-22))];n=len(A);tp=r[-1]                      # crease along the top
    near=[m[0] if t.v[i][2]>15 else m[1] if t.v[i][2]>-9 else m[2] for i in tp]
    for i in range(n):
        j=(i+1)%n;t.f.append((tp[i],tp[j],near[i]))
        if near[i]!=near[j]:t.f.append((tp[j],near[j],near[i]))
    P.append(t)
    b=Part('brim',dict(pose=4,side=1,back=1));A=around([0,9,19,29,40,52,64,77,90,103,116,130,146,163]);r=[]
    for yb,ys,yf,w,db,df in((277,277,277,40,-47,50),(287,277.5,284.5,59,-66,71),(297,270,289.3,79.5,-85,91),(299.5,274,291.8,80.5,-86,92),(291,283,288,60,-67,72),(283,284,283,40,-47,50)):r.append([b.add(*q) for q in sect(A,w,db,df,2,2.05,(yb,ys,yf))])
    b.lofts(r+[r[0]]);P.append(b)
    # ------------------------------------------------------------ NECK, COLLAR
    n=Part('neck',dict(pose=1.5,side=1,back=1));A=around([0,20,45,80,115,150]);r=[[n.add(*q) for q in sect(A,*a)] for a in((29,-36,24,-6,2.1,(326,336,348)),(29,-37,24,-6,2.1,(338,350,366)),(32,-40,33,-6,2.1,(350,362,384)),(40,-44,43,-6,2.1,(362,376,402)))];n.lofts(r);P.append(n)
    c=Part('collar',dict(pose=1.3,side=1.2,back=1),'shell')
    top=[(3,398,46),(10,375,38),(20,367.5,30),(28.5,353,14),(31,346,-6),(21,341,-32),(0,339,-42)];mid=[(4,398.5,48),(19,383,42.5),(30,370,32),(36,358,14),(34,348,-9),(24,343,-35),(0,341.5,-46)];bot=[(5,405,42),(27,393,35),(38,376,22),(40,366,6),(36.5,355,-13),(26,349,-35),(0,347,-46)]
    c.lofts([[c.add(*q) for q in w]+[c.add(-x,y,d) for x,y,d in w[-2::-1]] for w in(top,mid,bot)],False);P.append(c)
    # ------------------------------------------------------------ PONCHO: columns from the front point over the arm to the back point
    CL=[[(0,395,45),(0,411,55),(0,437,63),(4,470,70),(8,517,67)],[(17,386,45),(24,402,53),(32,428,59),(44,455,64),(52,497,62)],[(32,370,35),(45,385,44),(62,405,49),(80,440,51),(94,481,48)],[(43,357,17),(62,367,24),(88,385,27),(114,425,25),(134,460,18)],
        [(47,351,-5),(72,361.5,-8),(112,381,-14),(140,408,-17),(165,438,-17)],[(42,349,-26),(66,361,-39),(98,384,-54),(124,425,-58),(142,474,-54)],[(30,348,-43),(46,360,-59),(66,390,-73),(84,440,-82),(100,521,-82)],[(15,349,-52),(22,364,-69),(32,395,-85),(44,450,-92),(56,546,-87)],[(0,349,-55),(0,367,-73),(0,400,-89),(8,460,-94),(27,567,-84)]]
    M=[[(-x,y,d) for x,y,d in q] for q in CL];M[7][4]=(-56,523,-88);M[6][4]=(-100,488,-80);M[1][4]=(-52,496,62)
    p=Part('poncho',dict(pose=1.5,front=.85,side=.62,back=1),'shell');C=np.array(CL+M[7:0:-1],float);n=len(C)
    # the same cloth hanging over the lowered, crossed arms: this is the shape that counts, the A-pose one above only says where the art goes
    CX_=[[(0,398,48),(0,412,56),(0,436,64),(2,466,68),(4,500,68)],[(16,393,46),(24,405,54),(32,430,61),(42,460,66),(54,488,66)],[(29,386,38),(46,396,46),(62,415,54),(78,445,62),(84,476,64)],[(39,366,20),(62,372,26),(92,392,36),(110,425,48),(112,464,56)],
        [(39,351,-5),(68,362,-8),(110,387.5,-10),(127,428,2),(139,465,12)],[(35,349.5,-26),(56,361,-38),(95,387,-46),(116,428,-44),(127,480,-36)],[(27,348,-43),(44,360,-59),(66,390,-73),(86,440,-79),(103,512,-74)],[(14,347,-52),(22,362,-69),(32,395,-85),(44,450,-92),(56,543,-88)],[(0,347,-55),(0,365,-73),(0,400,-89),(8,460,-94),(27,567,-84)]]
    MX=[[(-x,y,d) for x,y,d in q] for q in CX_];MX[7][4]=(-56,523,-88);MX[6][4]=(-101,490,-75)
    from scipy.interpolate import CubicSpline
    def grid(C):
        C=np.array(C,float);n=len(C);C=CubicSpline(np.arange(5),C,axis=1)(np.linspace(0,4,11));o=[]
        for i in range(n):a,b,c,e=C[i-1],C[i],C[(i+1)%n],C[(i+2)%n];o+=[b,(9*(b+c)-a-e)/16]
        return np.array(o)
    G=grid(CL+M[7:0:-1]);H=grid(CX_+MX[7:0:-1]);nc,nr=G.shape[:2]
    th=np.arange(nc)*2*pi/nc;fo=np.sin(th*7+.6)*np.linspace(0,1,nr)[:,None]**1.4*2.6;rad=H*np.array((1,0,1))-(0,0,-10);rad/=np.linalg.norm(rad,axis=2,keepdims=True);H=H+rad*fo.T[...,None]      # folds deepen towards the hem
    r=[[p.add(*G[i,j]) for i in range(nc)] for j in range(nr)];p.lofts(r);p.a=[tuple(v) for v in p.v];hx=np.array([H[i,j] for j in range(nr) for i in range(nc)])
    p.w=[rig.weights('poncho',*v) for v in p.a];p.v=[tuple(v) for v in rig.unpose(hx,p.w)];p.x=hx;P.append(p)
    # ------------------------------------------------------------ SHIRT
    t=Part('torso',dict(pose=10,front=.9,side=1,back=1));A=around([0,18,40,64,90,116,146])
    r=[[t.add(*q) for q in sect(A,*a)] for a in((50,-40,30,-6,2.1,(368,372,392)),(80,-56,42,-8,2.2,(388,390,408)),(84,-68,55,-8,2.4,(425,425,430)),(83,-72,61,-6,2.4,(465,465,468)),(82,-66,62,-2,2.4,(500,500,500)),(81.5,-58,63,0,2.4,(531,531,531)),(84,-61,66,2,2.4,(553,553,555)),(79,-55,62,3,2.4,(566,569,573)),(76,-51,57,3,2.4,(576,578,584)))]
    t.cap(r[0]);t.lofts(r);P.append(t)
    def aring(p,top,bot,d0,hd,n=8,flat=2.2):
        c=(np.array(top,float)+bot)/2;h=(np.array(top,float)-bot)/2;r=[]
        for i in range(n):a=2*pi*i/n;q=c+h*spow(cos(a),2/flat);r.append(p.add(q[0]-CX,q[1],d0+hd*spow(sin(a),2/flat)))
        return r
    AV=dict(pose=1.6,back=.6,mir=1);s=Part('sleeve_L',AV);r=[aring(s,*q) for q in(((570,396),(568,452),-14,26),((606,418),(596,466),-16,25),((636,433),(620,482),-17,27),((662,441),(636,496),-17,30),((676,455),(645,505),-17,29),((686,466),(653,511),-17,29),((696,476),(661,518),-17,28),((713,492),(675,532),-17,26),((730,508),(696,547),-18,23),((743,519),(710,556),-18,20),((746,527),(720,556),-18,17.5))];s.lofts(r);P+=[s,s.mirror('sleeve_R')]
    s=Part('cuff_L',AV);r=[aring(s,*q) for q in(((747,527),(719,557),-18,19),((767,547),(741,574),-18,20),((763,549),(744,568),-18,14),((756,543),(737,561),-18,12))];s.lofts(r);s.cap(r[-1]);P+=[s,s.mirror('cuff_R')]
    P+=hand()
    # ------------------------------------------------------------ TROUSERS
    p=Part('pelvis');A=around([0,18,40,64,90,116,146]);r=[[p.add(*q) for q in sect(A,*a)] for a in((78,-51,57,3,2.4,(580,584,590)),(81,-58,58,2,2.4,(612,612,612)),(83,-61,56,0,2.4,(645,645,642)),(83.5,-52,51,0,2.4,(662,658,656)),(34,-34,48,0,2.2,(676,675.5,675.5)))];p.lofts(r);p.cap(r[-1]);P.append(p)
    def tube(name,spec,half=(0,30,62,90,118,150),p_=2.2,views=None):
        l=Part(name,views or dict(pose=2.2,side=1,back=1));r=[];An=around(half)
        for y,xi,xo,x0,x1,*yf in spec:
            db,df=X(x0),X(x1);r.append([l.add((xi+xo)/2+(xo-xi)/2*x,yy,d) for x,yy,d in sect(An,1,db,df,(db+df)/2,p_,(yf[1] if len(yf)>1 else y,y,yf[0] if yf else y))])
        l.lofts(r);return l,r
    l,r=tube('leg_L',[(650,4,82,960,1070),(678,1.5,84,969,1068),(705,8,86.5,973,1064),(738,16,89.5,977,1058),(772,25,90,981,1051),(795,28.5,93,975,1049),(808,28,91,972,1046),(822,32,95,967,1041),(838,30,100,961,1037),(846,30,98,963,1038),(858,40,92,968,1032,864),(866,50,86,976,1024,872)]);
    VX,VY=(32,40,52,60,72,80,86,95),(858,860,862.5,866,875,867,861.5,857)
    def vee(p,ring,o,x0=None):
        for n_,i in enumerate(ring):
            x,y,d=p.v[i]
            if n_==0 and x0:x=x0
            if n_ in(0,1,2,len(ring)-1,len(ring)-2):y=np.interp(x,VX,VY)+o
            p.v[i]=(x,y,d)
    vee(l,r[-2],-3,72);vee(l,r[-1],6,72);l.cap(r[-1]);P+=[l,l.mirror('leg_R')]
    # ------------------------------------------------------------ BELTS, BUCKLES, HOLSTERS
    A24=around([0,8,16,26,38,50,62,74,84,95,110,128,152]);b=Part('belt');A16=around([0,14,32,55,78,102,126,152]);r=[]
    for o,q in((-3,(565,569.5,577.3)),(3,(565,569.5,577.3)),(3,(586,592,600)),(-3,(586,592,600))):r.append([b.add(*v) for v in sect(A16,79+o,-53-o,60+o*.8,3,2.4,q)])
    b.lofts(r);P.append(b)
    def gbelt(name,yf,yb,hh,o0):
        """slanted band; yf/yb: centre height over x, front and back"""
        b=Part(name);r=[]
        for o,s in((-9,-1),(3,-1),(3,1),(-9,1)):
            q=[]
            for x,_,d in sect(A24,82+o0+o,-60-o0-o,61+o0+o,1,2.4,(0,0,0)):k=np.clip((d+20)/40,0,1);q.append(b.add(x,np.interp(x,*yf[(s+1)//2])*k+(np.interp(x,*yb)+s*hh)*(1-k),d))
            r.append(q)
        b.lofts(r);return b
    P.append(gbelt('gunbelt2',(((-88,0,60,88),(622,613,610,612.5)),((-88,20,75,88),(638,625,640,642))),((-88,0,88),(616,600,619)),12,.5))
    P.append(gbelt('gunbelt',(((-88,-35,-20,16,82),(613.5,604,608,592.5,574.5)),((-88,-70,-30,-14,18,84),(642,641,633,627,620,600))),((-88,0,88),(615,592.5,584)),13,3.5))
    # cartridges in their loops, where the art shows them
    b=Part('round',dict(back=1));zg=[p for p in P if p.name=='gunbelt'][0].v;zg=np.array([v for v in zg])
    def rounds(L,sg):
        for x,y,tl in L:
            x=(x-CX) if sg>0 else (BX-x);k=abs(x)/87;d=(61+6.5) if sg>0 else -(60+6.5);c=2+(d-2)*(1-min(k,.985)**2.4)**(1/2.4);n=np.array((x/87.**2*abs(x/87)**.4*87,0,(c-2)/abs(d)));n/=np.linalg.norm(n);u=np.array((tl,1.,0));u/=np.linalg.norm(u);w_=np.cross(u,n);w_/=np.linalg.norm(w_);o_=np.array((x,y,c))
            r=[[b.add(*(o_+u*h+n*(q*cos(a)+1.2)+w_*q*sin(a))) for a in np.arange(6)*pi/3] for h,q in((-9.5,2.2),(-8,3.4),(7.5,3.4),(8.5,3))];b.lofts(r);b.cap(r[0]);b.cap(r[-1])
    rounds([(1513,583,-.05),(1520,584,-.05),(1527.5,585,-.05),(1535.5,586.5,-.05),(1545.5,588,-.05),(1617,600,-.12),(1626,602.5,-.12),(1634.5,604.5,-.12),(1642.5,607,-.12),(1650,609,-.12),(1657.5,611,-.12)],-1);P.append(b)
    b=Part('buckle',dict(pose=1))
    for O,I_,d0 in(([(-14,579.5),(15,579.5),(15,594),(-11.5,599)],[(-9,583.5),(11,583.5),(11,593),(-8,594)],64),([(-18.3,602),(13.5,594.5),(19.7,621),(-8.5,628.7)],[(-11.5,604.3),(9,599.8),(13.5,617.5),(-6.5,623)],69)):
        r=[[b.add(q[0],q[1],d0+z) for q in w] for w,z in((O,-4),(O,3.5),(I_,3.5),(I_,0))];b.lofts(r);b.cap(r[-1]);b.cap(r[0])
    P.append(b)
    def hring(p,y,xi,xo,x0,x1,dy=0):return [p.add((xi+xo)/2+(xo-xi)/2*x,y+dy*(1 if abs(d-X((x0+x1)/2))<8 else 0),d) for x,_,d in sect([deg(45*i) for i in range(8)],1,X(x0),X(x1),X((x0+x1)/2),3.2,(0,0,0))]
    HV=dict(pose=1.15,side=1.3,back=1);h=Part('holster_L',HV);r=[hring(h,*q) for q in((639,85,116.5,996,1047,-3),(655,86,115,1000,1046),(676,87,113,1005,1043),(700,88,111,1008,1042),(720,89,108.5,1010,1041),(728,92,105,1014,1036))]
    i=[hring(h,*q) for q in((640,88,113.5,1000,1043,-3),(668,90,111,1006,1040))];h.lofts([i[1],i[0]]+r);h.cap(r[-1]);h.cap(i[1]);P+=[h,h.mirror('holster_R')]
    h=Part('hstrap_L',HV);r=[hring(h,*q) for q in((671,86,112,1004,1043),(671.5,85,115.5,1001,1047),(683,86,114.5,1003,1046.5),(683.5,87,111,1006,1043))];h.lofts(r+[r[0]]);P+=[h,h.mirror('hstrap_R')]
    h=Part('hplate_L',dict(pose=1));r=[]
    for y,x0,x1,a,c in((618,70,85.5,1002,1048),(640,73,88,1000,1048),(690,78,90,1004,1044),(729,87.5,92,1010,1040)):r.append([h.add(*q) for q in((x0,y,X(a)),(x1,y,X(a)),(x1,y,X(c)),(x0,y,X(c)))])
    h.lofts(r);h.cap(r[0]);h.cap(r[-1]);P+=[h,h.mirror('hplate_R')]
    # ------------------------------------------------------------ BOOTS, SPURS
    l,r=tube('shaft_L',[(868,43,90,972,1022),(856,34,98,963,1031,873,863),(880,38,97,963.5,1029,890),(900,42.5,95,965,1026.5),(920,46.5,93,966,1024),(930,46,96,963,1026),(939,48,94,967.5,1023),(952,50,95,965,1026),(968,51,95,965,1032)]);vee(l,r[1],0,72);vee(l,r[0],9);P+=[l,l.mirror('shaft_R')]
    b=Part('boot_L',dict(pose=3,side=1,back=1));rs=[]
    for z,yt,ti,to,xi,xo,ys,yb in((962.5,958,58,86,50,95,978,997.5),(966,948,55,90,49.5,96,978,998.5),(1003,946,54,95,49,99,980,998.5),(1005,945.5,54,95,49.5,99.5,980,990.5),(1025,943,55,97,52,102,982,992),(1036,955,58,99,55,107,984,998.5),(1055,969.5,62,105,59,115,986,998.5),(1083,972.5,71,111,64,118.5,987,998.5),(1091,985,74,113,68,118,990,998),(1094,990,78,110,74,114,992,995)):
        rs.append([b.add(*q) for q in((xi,yb,X(z)),(xi-.5,ys,X(z)),(ti,yt+4,X(z)),((ti+to)/2,yt,X(z)),(to,yt+4,X(z)),(xo+.5,ys,X(z)),(xo,yb,X(z)))])
    b.lofts(rs);b.cap(rs[0]);b.cap(rs[-1]);P+=[b,b.mirror('boot_R')]
    s=Part('strap_L');a=[];c=[]                                                   # spur leather over the instep
    U=[(99,966,1016),(103,955,1027),(94,945,1034),(76,941.5,1036),(59,946,1034),(50,957,1027),(48,966,1016)]
    V=[(100.5,974,1021),(107,966,1034),(98,957,1042),(77,953.5,1044),(58,957,1041),(49,967,1033),(47.5,974,1021)];cen=np.array((75,975.));r=[]
    for w,o in((U,0),(U,3),(V,3),(V,0)):r.append([s.add(cen[0]+(x-cen[0])*(1+o/30),y+4-o*.8,X(z)+o*.3) for x,y,z in w])
    s.lofts(r+[r[0]],False);s.f+=[tuple(q[0] for q in r),tuple(q[-1] for q in r)];P+=[s,s.mirror('strap_R')]
    s=Part('spur_L',dict(side=1));r=[]
    for x,z,y in((101,1017,966),(99.5,995,965),(96.5,966,961.5),(82,959,960),(74,957,960),(66,959,960),(49,966,961.5),(46.5,995,965),(46,1017,966)):
        q=np.array((x-73.,(z-990.)*.6));q/=np.linalg.norm(q);r.append([s.add(x+q[0]*a_,y+b_,X(z)+q[1]*a_) for a_,b_ in((0,-3.6),(2.4,-3.6),(2.4,3.6),(0,3.6))])
    s.lofts(r);s.cap(r[0]);s.cap(r[-1])
    for sg,x0 in((1,101),(-1,46)):
        r=[[s.add(x0+sg*o,966+q*sin(a),X(1016)+q*cos(a)) for a in np.arange(8)*pi/4] for q,o in((8.5,-2),(8.5,4),(4.5,5.5))];s.lofts(r);s.cap(r[0]);s.cap(r[-1])
    r=[[s.add(x,y,X(z)) for x,y in((71,956.5),(76,956.5),(76,962.5),(71,962.5))] for z in(960,946)];s.lofts(r);s.cap(r[0]);s.cap(r[-1])
    A=np.arange(16)*pi/8;r=[[s.add(73.5+x,958.5+(13 if i%2==0 else 6.8)*sin(a+.2),X(946)+(13 if i%2==0 else 6.8)*cos(a+.2)) for i,a in enumerate(A)] for x in(-1.6,1.6)];s.loft(*r);s.cap(r[0]);s.cap(r[1]);P+=[s,s.mirror('spur_R')]
    return P
def hand():
    """right fist as drawn in the pose picture (back of the hand to the viewer), then mirrored"""
    P=[];V=dict(pose=1,mir=.93)
    A=lambda p,x,y,w:p.add(*hand3(x,y,w),q=(x,y))
    p=Part('hand_R',V);O=[(523,778),(556,752),(590,716),(612,703),(638,712),(652,732),(655,762),(652,790),(634,812),(600,833),(560,846),(531,848)];c=np.array((590.,775.));r=[]
    for f,w in((.90,-6),(1,1),(1,7),(.80,12.5)):r.append([A(p,*(c+(np.array(q)-c)*np.array((1 if q[0]<535 else f,f))),w*(.8 if q[0]<535 else 1)) for q in O])
    p.lofts(r);p.cap(r[0]);i=len(p.v);p.cap(r[-1]);x,y,d=p.v[i];p.v[i]=(x,y,d+1.5)
    def tubeb(C,rad,n=6):
        """tube along picture-space points (x,y,w); radii in picture units"""
        C=np.array(C,float);C[:,2]*=2.36;R_=[]
        for i,q in enumerate(C):
            t=C[min(i+1,len(C)-1)]-C[max(i-1,0)];t/=np.linalg.norm(t);a=np.cross(t,(0,0,1.) if abs(t[2])<.8 else (1.,0,0));a/=np.linalg.norm(a);b=np.cross(t,a);k=rad[i]
            R_.append([A(p,*(lambda v:(v[0],v[1],v[2]/2.36))(q+k*(a*cos(z)+b*sin(z)))) for z in np.arange(n)*2*pi/n+pi/n])
        p.lofts(R_);p.cap(R_[0]);p.cap(R_[-1])
    tubeb([(612,734,8),(648,730,8.5),(664,734,1),(664,738,-10),(640,742,-17),(618,744,-17)],(9,13,13,12.5,11.5,8))
    tubeb([(612,762,8),(650,759,8.5),(667,763,1),(667,766,-10),(642,768,-17),(620,770,-17)],(9,13,13,12.5,11.5,8))
    tubeb([(612,788,7),(648,786,7.5),(666,788,1),(666,790,-9),(642,793,-16),(622,794,-16)],(9,12,12.5,12,11,8))
    tubeb([(600,722,7),(632,711,8.5),(658,699,7),(678,690,3)],(10,12.5,11,7.5))
    tubeb([(552,765,5),(576,727,5),(597,700,-3),(616,694,-13),(642,704,-16)],(12,15,13,11,8))
    P+=[p,p.mirror('hand_L')];return P
GA=deg(-42.5);GC=(54.9,403.2)      # direction of the barrel and centre of the cylinder in the pose drawing
def gun():
    """single-action revolver, traced from the one in his left-of-picture-right fist; x, y as drawn, third coordinate = half thickness. Only the grip, hidden by the hand, takes its art from the item picture"""
    V=dict(pose=1);P=[];u=np.array((cos(GA),sin(GA)));w=np.array((-u[1],u[0]))
    def slab(name,O,rows,Q=None,V=V):
        """outline swept through (inset factor, t) rows"""
        p=Part(name,V);c=np.mean(O,0);qc=np.mean(Q,0) if Q else c;r=[[p.add(*(c+(np.array(a)-c)*f),t,q=tuple(qc+(np.array(b)-qc)*f)) for a,b in zip(O,Q or O)] for f,t in rows];p.lofts(r);p.cap(r[0]);p.cap(r[-1]);P.append(p);return p
    sy=lambda a:[(f,-t) for f,t in a]+[(f,t) for f,t in a[::-1]]
    slab('gun_grip',[(55,424),(57.5,437),(61.5,453),(68,470.5),(47,490),(41,477),(36.5,460),(34,444),(37,431)],sy([(.86,6.5),(1,3.8)]),[(1219,824),(1210,830),(1204,838),(1204,871),(1164,870),(1173,846),(1181,827),(1190,815),(1210,806)],dict(gun=1))
    slab('gun_frame',[(63.5,378.7),(49,391),(35,403.5),(35.5,410),(38,418.5),(37,431),(43.5,431.5),(55,423.5),(71,417),(78,403.5),(75,391.5)],sy([(.95,6),(1,4.4)]))
    slab('gun_hammer',[(21.8,412.4),(27,411),(31,413.3),(36,409.5),(38,417),(31.5,418),(27,415.6)],sy([(1,2)]))
    slab('gun_sight',[(109.5,336.5),(110.2,331),(112,328.8),(117,328.5),(119,331)],sy([(1,1.2)]))
    def cyl(name,a,b,rows,n):
        a,b=np.array(a,float),np.array(b,float);d=b-a;L=np.linalg.norm(d);d/=L;n_=np.array((-d[1],d[0]));p=Part(name,V);r=[]
        for t,q in rows:
            c=a+d*(t if t>=0 else L+t+1);r.append([p.add(*(c+n_*q*cos(z)),q*sin(z)) for z in np.arange(n)*2*pi/n+pi/n])
        p.lofts(r);p.cap(r[0]);p.cap(r[-1]);P.append(p)
    cyl('gun_cyl',(45.2,411.8),(64.8,394.8),[(-3.5,5),(-2.2,8.6),(0,10.4),(-1.8,10.4),(-1,9)] if 0 else [(0,10.2),(1.5,10.6),(24.4,10.6),(25.9,10.2)],12)
    cyl('gun_barrel',(67,385.5),(127.4,330.3),[(0,5.4),(81.6,5.4),(81.7,2.8),(76,2.5)],8);cyl('gun_rod',(74,393.5),(115,354.6),[(0,3),(56.3,3)],6);cyl('gun_tab',(111,351.8),(109.6,361),[(0,2),(7.6,2)],4)
    p=Part('gun_guard',V);O=[(70.5,415.5),(75.3,421.5),(76,428),(74,434.5),(69,438.6),(63,438.3),(56,434)];I_=[(69,419.5),(72.6,423.5),(73,428.5),(71.6,432.8),(68,435.6),(63.8,435.3),(58,431.5)];r=[[p.add(*q,t) for q in w_] for w_,t in((O,-2),(O,2),(I_,2),(I_,-2))];p.lofts(r+[r[0]],False);P.append(p)
    slab('gun_trigger',[(61,420.5),(64.5,419),(66,426),(69,430),(65.5,428.5)],sy([(1,1.1)]),None,{})
    return P
def prop(v):
    """drawing -> loose prop axes: along the barrel, up, sideways (units), origin in the grip"""
    v=np.asarray(v,float);u=np.array((cos(GA),sin(GA)));q=v[:,:2]-(48,450);return np.c_[q@u,q@np.array((u[1],-u[0])),v[:,2]]
# (outer point, inner point, depth, half depth) of the sleeve rings as drawn in the signature pose
SLR=[((-104,392),(-58,404),-12,26),((-116,425),(-62,432),0,26),((-122,462),(-68,460),14,27),((-130.5,503),(-82,482),32,28),((-126,528),(-88,487),40,29),((-111,545.5),(-84,486.5),46,28),((-93,546),(-74,484.5),54,26),((-78,543),(-62,481.5),66,23),((-54,536),(-46,474.5),80,20),((-28,525),(-31,473.5),94,18),((-14,513),(-26,473),98,16)]
CUR=[((-13.5,514),(-26.5,472),98,17),((16,500.5),(1.5,460.7),105,17),((12.5,497.5),(2,464),105,12.5),((4,499),(-7,467),104,11)]
SLL=[((104,392),(58,404),-12,26),((116,425),(62,432),0,26),((122,462),(68,460),12,27),((130,505),(82,482),26,28),((128,526),(88,488),32,28),((116,544),(84,488),36,27),((96,546.5),(74,487),42,25),((79,543),(61,484),50,22),((56,536.5),(46,480),60,19),((31,526),(31,474),70,17),((17,517),(27,473),74,15.5)]
CUL=[((16.5,517.5),(27.5,472),74,16.5),((-13,503),(0,462),80,16.5),((-10,500),(-1,466),80,12),((-2,501),(7,469),79,11)]
def rings(S):
    o=[]
    for a,b,d,h in S:
        c=(np.array(a,float)+b)/2;v=(np.array(b,float)-a)/2
        for i in range(8):t=2*pi*i/8;o.append((*(c+v*spow(cos(t),2/2.2)),d+h*spow(sin(t),2/2.2)))
    return np.array(o)
HELD={}
def pose_shapes(P):
    """gives every part its signature-pose shape x (what is drawn), keeps the turnaround shape a for the side and back art, and binds v"""
    D={p.name:p for p in P}
    for p in P:
        if p.w is None:p.w=[rig.weights(p.name,*v) for v in p.v]
        if p.a is None:p.a=[tuple(v) for v in p.v]
        if p.x is None:p.x=rig.pose(p.v,p.w)
    for k in('Right','Left'):      # sleeve weights ring by ring: a tight elbow keeps its volume when the arm opens
        U,L=k+'UpperArm',k+'LowerArm';D['sleeve_'+k[0]].w=[dict(q) for q in({U:.6,k+'Shoulder':.4},{U:.92,k+'Shoulder':.08},{U:1},{U:.93,L:.07},{U:.73,L:.27},{U:.27,L:.73},{U:.07,L:.93},{L:1},{L:1},{L:1},{L:.9,k+'Hand':.1}) for _ in range(8)]
        D['cuff_'+k[0]].w=[{L:.75,k+'Hand':.25}]*len(D['cuff_'+k[0]].v)
    for n,S in(('sleeve_R',SLR),('cuff_R',CUR),('sleeve_L',SLL),('cuff_L',CUL)):
        x=rings(S);p=D[n];m=len(p.v)-len(x)
        if m:x=np.r_[x,[x[-8:].mean(0)]]
        p.x=x
    for sg,k in((1,'Right'),(-1,'Left')):
        w={k+'Hand':1.};h=D['hand_'+k[0]];z0=rig.WRIST[k][2]+5
        mp=lambda q:art.bust2art(np.c_[522+sg*(np.array(q,float)[:,0]-522),np.array(q,float)[:,1]])
        d=np.array(h.a)[:,2]+18;h.x=np.c_[mp(h.q),z0+d];h.w=[w]*len(h.v);h.a=None
        G=gun()
        for g in G:g.x=np.array(g.v)*(sg,1,1)+(0,0,z0-6);g.w=[w]*len(g.v);g.name+='_'+k[0]
        HELD[k]=G
    for p in P:
        if base(p) in('spur','strap'):s=1 if p.name[-1]=='L' else -1;p.x=np.array(p.x);p.x[:,0]=s*(75+(p.x[:,0]*s-75)*.86)
    return P
def coords(p,n):
    if n=='pose':return (np.array(p.x)[:,:2]-VO[n])*KV[n]
    v=np.array(p.a if p.a is not None else p.v)
    if n in('hand','gun'):q=np.array(p.q,float)
    elif n=='bust':v=np.array(p.x if p.x is not None else p.v);q=np.c_[522+v[:,0]*2.36,223+(v[:,1]-228)*2.406]
    else:q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.c_[SX+v[:,2],v[:,1]]
    return (q-VO[n])*K
ARM=('sleeve','cuff','hand')
def base(p):return p.name.split('_')[0]
def inview(p,n):
    k=base(p)
    if n=='pose':return True
    if n=='gun':return p.name.startswith('gun_grip')
    if n in('bust','hand') or k in('hand','gun'):return False
    return not(n=='side' and (p.name.endswith('_L') or k in ARM))
def sil(P,n):
    r=np.zeros(ART[n][1].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f:cv2.fillPoly(r,[np.round(q[list(f)]*16).astype(np.int32)],1,shift=4)
    return r>0
def cont(m):
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5);return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=5,lim=7):
    """pull silhouette vertices onto the painted outline"""
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in('front','side','back'):
            tgt=cont(ART[n][1]);tt=cKDTree(tgt);src=cKDTree(cont(sil(P,n)))
            for p in P:
                k=base(p)
                if not inview(p,n) or k in('brim','poncho','round','buckle','pelvis','neck','collar','head','ear','hair','spur','strap','gunbelt','gunbelt2','hplate','hstrap'):continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2:continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<lim:mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            for i in range(len(p.v)):
                m=mv.get((id(p),i))
                if not m:continue
                x,y,d=p.v[i];fb=[(dl[0]*(1 if n=='front' else -1),dl[1]) for n,dl in m if n!='side'];sd=[dl for n,dl in m if n=='side']
                if fb:a=np.mean(fb,0)*.6;x+=a[0];y+=a[1]
                if sd:
                    d+=sd[0][0]*.6
                    if not fb:y+=sd[0][1]*.4
                p.v[i]=(x,y,d)
    return P
def build():
    P=snap(build0());D={p.name:p for p in P}
    for nm,L in D.items():
        if not nm.endswith('_L') or nm=='hand_L':continue
        R=D[nm[:-1]+'R']
        for i in range(len(L.v)):x=(L.v[i][0]-R.v[i][0])/2;y=(L.v[i][1]+R.v[i][1])/2;d=R.v[i][2];L.v[i]=(x,y,d);R.v[i]=(-x,y,d)
    import fit;P=fit.fit(pose_shapes(P))
    for p in P:
        if p.name[:6]=='sleeve':p.w=rig.elbow(p.x,p.a,p.w)
    for p in P+HELD['Right']+HELD['Left']:p.v=[tuple(v) for v in rig.unpose(p.x,p.w)]
    return P
