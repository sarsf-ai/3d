"""Brida - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = her left | y: sheet Y (down, ground=1030) | d: depth, + = forward (side-view X - 1000)"""
import numpy as np
sin,cos,pi=np.sin,np.cos,np.pi
class Part:
    def __init__(s,name,side=(1,0),bias=(1,1,1),kind='closed'):
        s.name=name;s.v=[];s.sc=[];s.f=[];s.side=side;s.bias=bias;s.kind=kind
    def add(s,x,y,d,sc=None):
        s.v.append((float(x),float(y),float(d)));s.sc.append(sc if sc else (1000+d,y));return len(s.v)-1
    def loft(s,A,B,closed=True):
        n=len(A)
        for i in range(n if closed else n-1):
            j=(i+1)%n;s.f.append((A[i],A[j],B[j],B[i]))
    def fan(s,c,R,closed=True):
        n=len(R)
        for i in range(n if closed else n-1): s.f.append((c,R[i],R[(i+1)%n]))
    def mirror(s,name):
        m=Part(name,s.side,s.bias,s.kind);m.v=[(-x,y,d) for x,y,d in s.v];m.sc=list(s.sc);m.f=[tuple(reversed(f)) for f in s.f];return m
def spow(v,p): return np.sign(v)*abs(v)**p
def sect(angs,w,db,df,dw,p,ys):
    """super-elliptic cross-section; ys=(back,side,front) heights"""
    o=[]
    for a in angs:
        c=cos(a);x=w*spow(sin(a),2/p);k=spow(c,2/p)
        d=dw+(df-dw)*k if c>=0 else dw+(dw-db)*k
        y=ys[1]+(ys[2]-ys[1])*max(k,0)**1.5+(ys[0]-ys[1])*max(-k,0)**1.5
        o.append((x,y,d))
    return o
deg=np.deg2rad
def build0():
    P=[]
    # ---------------------------------------------------------------- HEAD
    h=Part('head',bias=(1.8,1,1))
    half=[0,11,30,57,90,120,150];ang=[deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
    #   yb  ys  yf   w   dw  df  dc  db  p
    R=[(210,210,210,25, 5,28,30,-17,2.0),(219,219,219,38.5, 5,46,48,-31,2.0),(229,228,228,44.5,3,57,59,-41,2.05),
       (242,242,242,49, 0,65,67,-48,2.1),(258,258,259,51.7,0,67,69,-50,2.15),(271,274,276,50.8,-4,61,62,-48,2.2),
       (283,284,285,47.8,-4,55.5,57.5,-43,2.2),(292,296,300,42.5,-2,53,66,-39,2.2),(298,302,307,37,1,52,58,-34,2.2),
       (306,310,316,29.8,5,50.5,56,-27,2.15),(312,318,325,23.8,10,46,52,-20,2.1),(317,324,333,15.8,14,42,49,-17,2.0)]
    rings=[]
    for k,(yb,ys,yf,w,dw,df,dc,db,p) in enumerate(R):
        s=sect(ang,w,db,df,dw,p,(yb,ys,yf));r=[]
        for i,(x,y,d) in enumerate(s):
            if i==0:d=dc
            if i in(1,len(s)-1):
                if k in(7,8):x*=.8;d+=1.5
            cm={6:(37.5,40.5,46.5),7:(34.5,36.5,42.5),8:(31,32.5,37)}.get(k)
            if cm and i in(3,4,5,9,10,11):x=np.sign(x)*cm[(i-3) if i<7 else 11-i]
            r.append(h.add(x,y,d))
        rings.append(r)
    h.fan(h.add(0,207.5,-3),rings[0])
    for a,b in zip(rings,rings[1:]):h.loft(a,b)
    h.fan(h.add(0,326,14),rings[-1]);P.append(h)
    RR=np.array(R)
    def ringat(y,col=None):
        return [np.interp(y,RR[:,1],RR[:,i]) for i in range(9)]
    # --- skin: forehead-to-chin relief
    f=Part('face',bias=(2.4,1,1));half=[0,8.5,18,30,45,64,90,120,150];ang=[deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
    I=lambda y,a:float(np.interp(y,[q[0] for q in a],[q[1] for q in a]))
    fw=[(236,42.5),(250,46),(262,46.5),(270,44.5),(277,40.3),(285,38.4),(292,37.2),(300,36),(307,34.6),(312,32.6),(316,30.6),(320,28),(325,23.8),(330,17.2),(333.5,9.5)]
    fd=[(236,50),(250,54),(262,55.5),(270,55.5),(281,53.5),(290,53.5),(300,52.5),(309,51),(316,50),(325,46.5),(333.5,42)]
    fc=[(236,51),(262,57),(270,58),(276,57.2),(283,57),(290,60),(296,64),(300.5,66.3),(303.5,64),(306.5,58.8),(310,57.8),(313.5,58.6),(315.7,57.2),(319,57.6),(323,54.2),(328,52.5),(332,49.5),(333.5,47)]
    sg=[(236,20),(270,14),(278,6),(290,4.8),(300.5,5.8),(307,8),(314,11),(325,11),(333,9)]
    rr=[]
    for y in(236,250,262,270,276,281.5,287.5,294,300.5,304.5,308.5,313.2,315.7,319,324,329,333.5):
        yb,ys=I(y,[(236,236),(285,283),(300,292),(316,306),(325,312),(333.5,317)]),I(y,[(236,236),(285,284),(300,296),(316,310),(325,318.5),(330,323.5),(333.5,327.5)])
        a=ringat(ys);db=a[7]+(4 if y<305 else 2);row=[]
        for i,(x,yy,d) in enumerate(sect(ang,I(y,fw),db,I(y,fd),I(ys,[(236,0),(283,-3),(296,-1),(310,5),(324,14)]),I(y,[(290,2.1),(312,2.35),(333,2.4)]),(yb,ys,y))):
            if abs(ang[i])<1.5:
                ax=abs(x);d+=(I(y,fc)-I(y,fd))*np.exp(-(ax/I(y,sg))**2)-2.4*np.exp(-((ax-19.5)/8)**2-((y-281.5)/5.5)**2)+1.0*np.exp(-((ax-23)/8)**2-((y-295)/7)**2)
            row.append(f.add(x,yy,d))
        rr.append(row)
    f.fan(f.add(0,228,2),rr[0])
    for a,b in zip(rr,rr[1:]):f.loft(a,b)
    f.fan(f.add(0,326,14),rr[-1]);f.f=[q for q in f.f if not(np.mean([f.v[i][2] for i in q])<-9 and np.mean([f.v[i][1] for i in q])<292)];P.append(f)
    # --- hair shell following the painted hairline
    g=Part('hair',bias=(1.7,1,1));half=[0,11,30,57,74,90,105,125,152];ang=[deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
    end={0:248,11:248,30:250,57:263,74:281,90:271,105:302,125:312,152:315.5,180:317};rows=[]
    for j in range(10):
        row=[]
        for q in ang:
            e_=end[int(round(abs(np.rad2deg(q))))];y=[210,219,228,241][j] if j<4 else 241+(e_-241)*(j-3)/6
            yb,ys,yf,w,dw,df,dc,db,p_=ringat(y,None)[:9];
            x,yy,d=sect([q],w,db,df,dw,p_,(yb,ys,yf))[0]
            if abs(q)<.01:d=dc
            row.append(g.add(x,y if j>3 else yy,d))
        rows.append(row)
    g.fan(g.add(0,207.5,-3),rows[0])
    for a,b in zip(rows,rows[1:]):g.loft(a,b)
    P.append(g)
    # --- bangs: strand cut-outs traced from the sheet, floating in front of the face
    import face as FC,trimesh
    from mathutils.geometry import delaunay_2d_cdt
    ct=np.array(FC.BANGS,float);n0=len(ct)
    inn=[(x,y) for y in np.arange(240,300,7.) for x in np.arange(482,560,6.) if cv2.pointPolygonTest(ct.astype(np.float32),(float(x),float(y)),True)>1.6]
    vo,_,fo,*_=delaunay_2d_cdt([tuple(map(float,q)) for q in list(ct)+inn],[(i,(i+1)%n0) for i in range(n0)],[],1,1e-4)
    skin_=trimesh.Trimesh(np.array(f.v),[t for q in f.f for t in([q] if len(q)==3 else [(q[0],q[1],q[2]),(q[0],q[2],q[3])])],process=False)
    bg=Part('bangs',bias=(5,.02,0),kind='front')
    for q in vo:
        x,y=q[0]-518.8,q[1];w=I(y,[(230,46),(242,49.5),(258,52),(276,51.5),(300,50)]);df=I(y,[(230,59.3),(242,67),(250,69),(259,70),(268,68),(277,64.5),(287,58),(299,51)])
        d=df*max(1-abs(x/w)**2.15,.02)**(1/2.15)+I(y,[(232,-.6),(242,.8),(250,1.6)])
        L=skin_.ray.intersects_location([(x,y,300)],[(0,0,-1)])[0]
        ax=abs(x);sm_=lambda v,a,b:np.clip((v-a)/(b-a),0,1)
        if len(L):
            zz=L[:,2].max();d=max(d,zz+3);k=sm_(ax,17,33)*sm_(y,250,284);d=d*(1-k)+max(zz+4.5,31)*k
        bg.add(x,y,d)
    keep=lambda t:cv2.pointPolygonTest(ct.astype(np.float32),tuple(map(float,np.mean([vo[i] for i in t],0))),False)>0
    bg.f=[tuple(t) for t in fo if keep(t)];P.append(bg)
    e=Part('ear_L',bias=(1,1.2,1))
    o=[e.add(*q) for q in[(47.5,273.5,-3),(50.5,277,-8),(49.5,288,-9),(43,300,-2),(37,303.5,6),(37.5,293,9),(42,279,8)]]
    e.fan(e.add(45.5,287,2),o);e.fan(e.add(37,287,-2),o);P+= [e,e.mirror('ear_R')]
    n=Part('neck');A8=[2*pi*i/10 for i in range(10)]
    r=[[n.add(*q) for q in sect(A8,*a)] for a in[(19.3,-18,26,3,2,(312,314,318)),(19.3,-22,21,0,2,(343,342,342)),(29,-29,21.5,-3,2,(354,353,368))]]
    n.loft(r[0],r[1]);n.loft(r[1],r[2]);P.append(n)
    # ---------------------------------------------------------------- PONYTAIL + TIE
    def pring(p,b,f,hw,n=8):
        r=[]
        for i in range(n):
            a=2*pi*i/n;c=cos(a);X=(b[0]+f[0])/2+(b[0]-f[0])/2*c;Y=(b[1]+f[1])/2+(b[1]-f[1])/2*c
            r.append(p.add(hw*sin(a),Y,X-1000))
        return r
    t=Part('tie');a=pring(t,(949,261),(958,287),13.2);b=pring(t,(944,269.5),(951,287),12.6);c=pring(t,(944,272),(949,284),6)
    t.loft(a,b);t.loft(b,c);P.append(t)
    p=Part('pony');rr=[pring(p,*q) for q in[((943,270),(950,286),9),((921,280),(947,298),18.5),((911,306),(946,312),20.8),((912,340),(951,338),21.8),((910,366),(954.5,362),26),((907.5,388),(949,388),24),((912,406),(941,406),20)]]
    for a,b in zip(rr,rr[1:]):p.loft(a,b)
    p.fan(p.add(1.5,448,-66),rr[-1])
    def strand(b,tip):
        i=[p.add(*q) for q in b];t=p.add(*tip)
        p.fan(t,i)
    for s in(1,-1):
        strand([(s*19,362,-68),(s*30,374,-66),(s*17,388,-58),(s*17,388,-76)],(s*(21.5 if s>0 else 26),416,-66))
        strand([(s*20,398,-66),(s*17,404,-60),(s*8,410,-66),(s*17,404,-76)],(s*17.5,439,-67))
    strand([(0,340,-88),(6,366,-86),(0,364,-84),(-6,366,-86)],(0,383,-106))
    strand([(0,396,-91),(8,404,-86),(0,412,-80),(-8,404,-86)],(3,431,-91))
    strand([(0,384,-50),(8,396,-55),(0,402,-64),(-8,396,-55)],(-3,421,-58.5))
    P.append(p)
    g=Part('locks',bias=(3,.01,0),kind='front')
    for s in(1,-1):
        i=[g.add(s*x,y,d) for x,y,d in((17,308,-44),(28.5,315,-44),(36.5,328,-44),(40.5,340,-44),(42.3,350,-44),(37,341,-44),(36.5,352,-44),(16,352,-44))]
        g.f+=[(i[0],i[1],i[7]),(i[1],i[2],i[5],i[7]),(i[2],i[3],i[5]),(i[3],i[4],i[5]),(i[5],i[6],i[7])]
    P.append(g)
    # ---------------------------------------------------------------- TORSO
    t=Part('torso',bias=(1.1,1,1));N=16;A=[2*pi*i/N for i in range(N)]
    T=[(28,-31.5,22,-6,2,(346,350,367)),(61.5,-36,35,-8,2.2,(358,359,382)),(62,-43.5,48,-6,2.3,(388,388,392)),(64,-45,60.5,-4,2.4,(404,405,400)),
       (66.5,-45,70,-2,2.5,(417,419,416)),(67.5,-43,76,0,2.5,(431,430,430)),(66,-40,73.5,2,2.45,(445,445,444)),(63.8,-37.5,66.5,5,2.3,(456,456,455)),
       (59.5,-33,66,8,2.2,(472,472,472)),(54.8,-28,64,10,2.2,(490,490,490)),(56.8,-28,62,10,2.2,(500,500,501)),(54.4,-26.5,61,11,2.2,(505,506,510))]
    r=[[t.add(*q) for q in sect(A,*a)] for a in T]
    for a,b in zip(r,r[1:]):t.loft(a,b)
    P.append(t)
    # ---------------------------------------------------------------- SLEEVES / ARMS / HANDS (her left, mirrored)
    def aring(p,top,bot,dc,hd,sy,n=8,flat=2.0):
        c=(np.array(top)+bot)/2;h=(np.array(top)-bot)/2;r=[]
        for i in range(n):
            a=2*pi*i/n;q=c+h*spow(cos(a),2/flat);d=dc+hd*spow(sin(a),2/flat);r.append(p.add(q[0]-519.5,q[1],d,(1000+d,sy)))
        return r
    out=(.59,.8)
    s=Part('sleeve_L',side=out)
    r=[aring(s,*q) for q in[((580,360),(580,424),-9,27,359),((601,357),(594,422.5),-10,30,366),((622,375),(608,437),-10,32.5,388),((643,387),(618,438),-10,31,410),((647.5,406),(620.5,437),-9,19.5,421),((661,409),(628,449.5),-8.5,25.5,438),((653,419),(637,441),-8.5,16,432)]]
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P+=[s,s.mirror('sleeve_R')]
    a_=Part('arm_L',side=out)
    r=[aring(a_,*q) for q in[((655,417.5),(635,443.5),-8.5,17.5,426),((688,446),(667,466.5),-9,16.5,460),((706,455.5),(687,486),-7.5,17.5,476),((722,467),(706,497),-3,17.3,494),((751,495),(736,514.5),3,14,520),((777,518),(766.5,533.5),7.5,11.8,541)]]
    for a,b in zip(r,r[1:]):a_.loft(a,b)
    k=aring(a_,(809.5,544),(792,552.5),12.5,19.3,565,8,3.2);a_.loft(r[-1],k);a_.fan(a_.add(281,548.5,12.5,(1012,565)),k)
    def finger(d0,d1,e0,e1,sy,L,root=((808.5,543.5),(793,552)),tip=((836.5,576),(829,580.5)),ry=564):
        T,B=[np.array(q,float) for q in root];t2,b2=[np.array(q,float) for q in tip];t2=T+(t2-T)*L;b2=B+(b2-B)*L
        mT=T+(t2-T)*.55+np.array((1.5,-1.2));mB=B+(b2-B)*.55+np.array((1,-1.));my=ry+(sy-ry)*.55
        rs=[]
        for (u,v,y,c0,c1) in((T,B,ry,d0,d1),(mT,mB,my,d0*.45+e0*.55,d1*.45+e1*.55),(t2,b2,sy,e0+1,e1-1)):
            rs.append([a_.add(q[0]-519.5,q[1],d,(1000+d,y)) for q,d in((u,c0),(u,c1),(v,c1),(v,c0))])
        a_.loft(rs[0],rs[1]);a_.loft(rs[1],rs[2]);a_.f.append(tuple(rs[2]))
    finger(-5.5,2,-4,1.5,590,.86);finger(3,11,5,12,598,.97);finger(12.5,20.5,16,23.5,598,1.);finger(21.5,30,29,36,592,.93)
    finger(15,29,36.5,45,577,1,((781,533),(768.5,542)),((798,568.5),(789.5,572)),545)
    P+=[a_,a_.mirror('arm_R')]
    # ---------------------------------------------------------------- SKIRT
    k=Part('skirt');S=[(54.6,-27,62,11,2.2,(505,506,509)),(57.6,-28.5,63.5,11,2.2,(522,521,524)),(72.5,-45,68,11,2.15,(545,543,547)),(89.5,-60,77,10,2.1,(580,580,580)),
       (105,-72,86,8,2.1,(625,625,625)),(120,-87,95,5,2.1,(680,678,682)),(134.3,-100,107,3,2.15,(738,725,745))]
    r=[[k.add(*q) for q in sect(A,*a)] for a in S]
    for a,b in zip(r,r[1:]):k.loft(a,b)
    q=[[k.add(*q) for q in sect(A,*a)] for a in[(126,-92,99,3,2.15,(734,721,741)),(130.5,-97,103,3,2.15,(751,741.5,759))]]
    k.loft(r[-1],q[0]);PET=len(k.f);k.loft(q[0],q[1]);k.kind='open';P.append(k)
    import trimesh
    tri=lambda pt:trimesh.Trimesh(np.array(pt.v),[t for f in pt.f for t in([f[:3],(f[0],f[2],f[3])] if len(f)==4 else [f])],process=False)
    body=tri(k)
    def hit(o,dirn,m=body):
        L,_,_=m.ray.intersects_location([o],[dirn]);
        return L[np.argmin(((L-o)**2).sum(1))]
    # ---------------------------------------------------------------- APRON
    a=Part('apron',bias=(1.3,1,1),kind='front');rows=[]
    #      edge x , y edge, y mid(.6), y centre
    for ex,ye,ym,yc,off in[(53,523,523,524,1.8),(57,541,541,541,2.5),(68,580,580,580,3.2),(79,625,625,625,3.6),(86.5,665,675,681,4.2),(92.5,685.5,698.5,703.5,7.5)]:
        row=[]
        for f in(-1,-.78,-.45,0,.45,.78,1):
            af=abs(f);y=np.interp(af,[0,.6,1],[yc,ym,ye]);x=ex*f;L=hit((x,y,400),(0,0,-1));row.append(a.add(x,y,L[2]+off))
        rows.append(row)
    for u,v in zip(rows,rows[1:]):a.loft(u,v,False)
    P.append(a)
    # ---------------------------------------------------------------- BELT (tilted loop)
    b=Part('belt',bias=(1.2,1,1),kind='radial');M=20;rg=[[],[],[],[]]
    for i in range(M):
        t_=2*pi*i/M;dx,dd=sin(t_),cos(t_)
        def surf(y):
            L=hit((dx*300,y,8+dd*300),(-dx,0,-dd));return np.hypot(L[0],L[2]-8)
        r0=surf(533)
        for _ in range(4):
            yc=535+.25*dx*r0+.12*(8+dd*r0);r0=surf(yc)
        for j,(yy,o) in enumerate(((yc-7,1),(yc-7,5),(yc+7.5,5),(yc+7.5,1))):
            rad=max(surf(yy),r0-3)+o
            rg[j].append(b.add(dx*rad,yy,8+dd*rad))
    for u,v in zip(rg,rg[1:]):b.loft(u,v)
    # buckle
    P.append(b)
    bk=Part('buckle',bias=(3,.6,1))
    c=[(531,554),(537,536.5),(557,541),(551,560.5)];L=max(hit((x-519.5,y,400),(0,0,-1))[2] for x,y in c)+5
    f_=[bk.add(x-519.5,y,L+3.5) for x,y in c];g_=[bk.add(x-519.5,y,L-3) for x,y in c]
    bk.f.append(tuple(f_));bk.loft(f_,g_);P.append(bk)
    st=Part('strap',bias=(3,.05,0),kind='front')
    for x,y in((52.5,520),(59,517),(74.5,538),(62,543)):
        try:z=hit((min(x,56+max(0,y-522)),y,400),(0,0,-1))[2]
        except Exception:z=20
        st.add(x,y,max(z,18)+5)
    st.f.append((0,1,2,3));P.append(st)
    # ---------------------------------------------------------------- POUCH
    p=Part('pouch',bias=(1.6,.0,1));n1=np.array((31,-29.))/np.hypot(31,29);nn=np.array((.68,.73))
    def pr(y,x1,W,T,d1,o=0):
        P1=np.array((x1,d1),float)+nn*o;P2=P1+n1*W;P0=P1-nn*T;P3=P2-nn*T
        return [p.add(q[0],y+dy,q[1]) for q,dy in((P0,1.5),(P1,2),(P2,-3.5),(P3,-3))]
    r=[pr(540,68,33,24,63),pr(546,69.5,36,26,66),pr(596,80,39.5,26,73),pr(603.5,82,33,23,71)]
    p.f.append(tuple(r[0]))
    for u,v in zip(r,r[1:]):p.loft(u,v)
    p.f.append(tuple(r[-1]))
    fl=[pr(y,x,W,0,d,2.6)[1:3] for y,x,W,d in((539,67,35,63),(547,69,37.5,66.5),(563,73.5,38.5,68.5))]
    p.loft(fl[0],fl[1],False);p.loft(fl[1],fl[2],False)
    cx=(np.array(p.v[fl[2][0]])+np.array(p.v[fl[2][1]]))/2;p.f.append((fl[2][0],p.add(cx[0]-2,cx[1]+6,cx[2]),fl[2][1]));P.append(p)
    # ---------------------------------------------------------------- BOW
    w=Part('bow',bias=(0,.8,2))
    for s in(1,-1):
        o=[w.add(s*x,y,d) for x,y,d in((7,511,-31),(30,512,-40),(50.5,530.5,-49),(37,548.5,-53),(7,523,-32))]
        w.fan(w.add(s*29,529,-57),o);w.fan(w.add(s*29,529,-41),o)
    kn=[[w.add(x,y,d) for x,y in((-8,507.5),(8,507.5),(7.5,525),(-7.5,525))] for d in(-28,-37)]
    w.loft(*kn);w.f.append(tuple(kn[1]));P.append(w)
    w=Part('tails',bias=(0,.5,2),kind='back')
    for s in(1,-1):
        q=[[w.add(s*x,y,d) for x,y,d in r] for r in(((9,523,-34),(1.5,523,-34)),((24,560,-61),(11.5,562,-61)),((40,600,-74),(20,613,-79)))]
        w.loft(q[0],q[1],False);w.loft(q[1],q[2],False)
    P.append(w)
    # ---------------------------------------------------------------- LEGS + SHOES
    l=Part('leg_L');Lr=[]
    for y,x0,x1,d0,d1 in((712,453,507,979,1042),(758,455.5,506,981,1038.5),(796,460,504.5,984,1031),(818,457.5,500.5,975.5,1025.5),(830,456,501,973,1022),(860,453,503,967,1019.5),(900,459.5,500,972.5,1015),(950,467.5,494.5,978,1011.5),(992,466.5,496,977,1012)):
        cx=519.5-(x0+x1)/2;hw=(x1-x0)/2;Lr.append([l.add(*q) for q in[(cx+hw*sin(a),y,(d0+d1)/2-1000+(d1-d0)/2*cos(a)) for a in A8]])
    for u,v in zip(Lr,Lr[1:]):l.loft(u,v)
    P+=[l,l.mirror('leg_R')]
    z=Part('shoe_L');rs=[]
    for d,yt,wt,wi,wo in((-30,988,7,11,12),(-22,984,14.5,17,17),(-4,991,16.5,20,19),(11,989,16,20.5,20),(19,979,13.5,21.5,21),(33,990,15,22,22.5),(55,1001,15,21,22),(75,1007.5,10,14,14),(80.5,1016,8,11,11)):
        cx=42.5;rs.append([z.add(*q) for q in((cx-wi,1030.5,d),(cx-wi,1015,d),(cx-wt,yt+4,d),(cx,yt,d),(cx+wt,yt+4,d),(cx+wo,1015,d),(cx+wo,1030.5,d))])
    for u,v in zip(rs,rs[1:]):z.loft(u,v)
    z.f.append(tuple(rs[0]));z.f.append(tuple(rs[-1]));P+=[z,z.mirror('shoe_R')]
    return P

import cv2
K=1.344;import os;S=os.path.dirname(os.path.abspath(__file__))+'/../ref/';WORK=os.path.dirname(os.path.abspath(__file__))+'/../work/';os.makedirs(WORK,exist_ok=True)
VO={'front':(195,195),'side':(885,195),'back':(1210,195)}
NEWHEAD=('face','hair','bangs')
MASK={n:cv2.imread(S+n+'.png',-1)[...,3]>0 for n in VO}
def coords(p,n):
    v=np.array(p.v)
    q=np.c_[v[:,0]+518.8,v[:,1]] if n=='front' else np.c_[1539.3-v[:,0],v[:,1]] if n=='back' else np.array(p.sc,float)
    return (q-VO[n])*K
def inview(p,n): return not(n=='side' and (p.name in('pouch','locks','strap') or p.name.endswith('_L'))) and not(n=='back' and p.name in('locks','strap'))
def sil(P,n):
    r=np.zeros(MASK[n].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f: cv2.fillConvexPoly(r,cv2.convexHull(np.round(q[list(f)]*16).astype(np.int32)),1,shift=4)
    return r>0
def cont(m): 
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5)
    return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=6,lim=11):
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in VO:
            tgt=cont(MASK[n]);src=cKDTree(cont(sil(P,n)))
            for p in P:
                if not inview(p,n):continue
                free=p.name[:3] in('arm','sle','pou','loc') or (n!='side' and p.name in('bow','tails'))
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2.2 or p.name=='tie' or (p.name in('head','hair','face') and n!='side' and p.v[i][1]>300) or p.name=='bangs' or (p.name=='face' and n!='side') or (p.name=='skirt' and p.v[i][1]>700) or (p.name=='shoe_R' and p.v[i][1]>1025):continue
                    if free: t=tgt[np.argmin(((tgt-q)**2).sum(1))]
                    elif p.name in('head','hair') and p.v[i][1]<222 or (p.name=='skirt' and p.v[i][1]>742):
                        c=tgt[abs(tgt[:,0]-q[0])<1.2]; 
                        if not len(c):continue
                        t=c[np.argmin(abs(c[:,1]-q[1]))];t=np.array((q[0],t[1]))
                    else:
                        c=tgt[abs(tgt[:,1]-q[1])<1.2]
                        if not len(c):continue
                        t=np.array((c[np.argmin(abs(c[:,0]-q[0])),0],q[1]))
                    dl=(t-q)/K
                    if np.hypot(*dl)>lim/K:continue
                    mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            arm=p.name[:3] in('arm','sle')
            for i in range(len(p.v)):
                m=mv.get((id(p),i))
                if not m:continue
                fb=[(dl[0]*(1 if n=='front' else -1),dl[1]) for n,dl in m if n!='side'];sd=[dl for n,dl in m if n=='side']
                x,y,d=p.v[i];sx,sy=p.sc[i]
                if fb: a=np.mean(fb,0)*.6;x+=a[0];y+=a[1];sy+=0 if arm else a[1]
                if sd:
                    if arm: sx+=sd[0][0]*.6;sy+=sd[0][1]*.6;d+=sd[0][0]*.4
                    else:
                        d+=sd[0][0]*.6;sx+=sd[0][0]*.6;y+=sd[0][1]*.3*(0 if fb else 1);sy=y
                p.v[i]=(x,y,d);p.sc[i]=(sx,sy)
    return P
def build():
    P=snap(build0())
    D={p.name:p for p in P}   # left limbs: use mirrored right side-view data
    for k in('arm','sleeve','leg','shoe','ear'):
        L,R=D[k+'_L'],D[k+'_R']
        for i in range(len(L.v)):
            x=(L.v[i][0]-R.v[i][0])/2;y=(L.v[i][1]+R.v[i][1])/2;d=R.v[i][2]
            L.v[i]=(x,y,d);R.v[i]=(-x,y,d);L.sc[i]=R.sc[i]
        R.f=[t for f in R.f for t in([f] if len(f)==3 else [(f[0],f[a],f[a+1]) for a in range(1,len(f)-1)])];L.f=[tuple(reversed(t)) for t in R.f]
    return P

def build_low():
    """hand-picked edge loops from the full model -> 810 tris incl. lining"""
    P=build();D={p.name:p for p in P};out=[]
    def new(n): 
        o=D[n];q=Part(n,o.side,o.bias,o.kind);q.v=[(x,y,d+(4.5 if n=='apron' else 0)) for x,y,d in o.v];q.sc=list(o.sc);out.append(q);return q
    def grid(q,N,cols,rows,base=0,closed=True,flip=False):
        R=[[base+r*N+c for c in cols] for r in rows]
        for a,b in zip(R,R[1:]):q.loft(a,b,closed)
        return R
    h=new('head');R=grid(h,14,[0,2,3,5,7,9,11,12],[1,3,4,5,7,9,11]);h.fan(168,R[0]);h.fan(169,R[-1])
    n=new('neck');grid(n,10,[0,2,3,5,7,8],[0,2])
    t=new('tie');grid(t,8,[0,2,4,6],[0,1])
    p=new('pony');R=grid(p,8,[0,2,4,6],[0,1,2,4,6]);p.fan(56,R[-1])
    for k in(0,1,2,3):   # strands: 5 verts each after index 57
        b=57+k*5;p.fan(b+4,[b,b+1,b+2,b+3])
    l=new('locks');l.f=[t for b in(0,8) for t in((b,b+1,b+7),(b+1,b+2,b+6,b+7),(b+2,b+4,b+5))]
    t=new('torso');grid(t,16,range(0,16,2),[0,1,3,5,7,9,11])
    def pair(n,fn):
        q=new(n+'_R');fn(q);q.f=[t for f in q.f for t in([f] if len(f)==3 else [(f[0],f[a],f[a+1]) for a in range(1,len(f)-1)])]
        m=new(n+'_L');m.f=[tuple(reversed(t)) for t in q.f]
    pair('ear',lambda q:q.f.extend([(7,0,2),(7,2,4),(7,4,6),(7,6,0)]))
    pair('sleeve',lambda q:grid(q,8,[0,1,3,4,5,7],[0,2,4,5]))
    def arm(q):
        grid(q,8,[0,2,4,6],[0,2,3,5,6]);b=57
        A=[[b+r*4,b+36+r*4+1,b+36+r*4+2,b+r*4+3] for r in(0,2)]
        # middle fingers are longest: stretch the mitten tip to them
        for i,j in zip(A[1],(b+24,b+25,b+26,b+27)):q.v[i]=tuple(np.array(q.v[i])*.3+np.array(q.v[j])*[.7,.7,0]+[0,0,q.v[i][2]*.7]);q.sc[i]=(q.sc[i][0],598)
        q.loft(*A);q.f.append(tuple(A[1]));T=[[b+48+r*4+c for c in range(4)] for r in(0,2)];a,b_=T;q.f+=[(a[0],a[1],b_[0]),(a[1],a[2],b_[2],b_[0]),(a[2],a[3],b_[2]),(a[3],a[0],b_[0],b_[2])]
    pair('arm',arm)
    pair('leg',lambda q:grid(q,10,[0,2,3,5,7,8],[0,3,5,7,8]))
    def shoe(q):
        R=grid(q,7,[0,2,3,4,6],[0,2,4,7]);q.f+=[tuple(R[0]),tuple(R[-1])]
        for i in range(7):q.v[49+i]=(q.v[49+i][0],q.v[49+i][1],q.v[49+i][2]+4)
    pair('shoe',shoe)
    k=new('skirt');grid(k,16,range(0,16,2),[0,2,4,6,8])
    u=Part('under');out.append(u);sk=np.array(k.v).reshape(-1,16,3)[:,::2];a=[u.add(*q) for q in sk[8]];b=[u.add(*q) for q in sk[5]*[.97,1,.97]];u.loft(b,a);u.f.append(tuple(b))
    a=new('apron');grid(a,7,[0,2,3,4,6],[0,2,4,5],closed=False)
    b=new('belt');M=20;R=[[j+i*4 for i in range(0,M,2)] for j in(1,2)];b.loft(*R)
    b.v=[(x*1.035,y,(d-8)*1.05+8) for x,y,d in b.v]
    g=new('strap');g.f=[(0,1,2)]
    b=new('buckle');b.f=[(0,1,2,3)];b.v=[(x,y,d+2.5) for x,y,d in b.v]
    p=new('pouch');p.f=[(0,1,2,3),(12,13,14,15)];p.loft([0,1,2,3],[12,13,14,15]);p.f+=[tuple(f) for f in D['pouch'].f[-4:] if max(f)>=16][-3:]
    w=new('bow');w.f=[f for f in D['bow'].f if len(f)==3 and (f[0] in(5,12))]+[D['bow'].f[-1]];w.v=[(x,y,d-6) for x,y,d in w.v];w.kind='back'
    w=new('tails');w.f=list(D['tails'].f)
    return out
def build_hi(): return [p for p in build() if p.name!='head']
