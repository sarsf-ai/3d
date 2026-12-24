"""Desert bandit grunt - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = his left | y: sheet Y (down, ground=1019) | d: depth, + = forward (side-view X - 1025)"""
import os,cv2,numpy as np
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=1.344;CX=500.;BX=1593.;SX=1025.;VO={'front':(155,222),'side':(910,222),'back':(1245,222)}
MASK={n:cv2.imread(S+n+'.png',-1)[...,3]>0 for n in VO}
class Part:
    def __init__(s,name,side=(1,0),bias=(1,1,1),kind='closed'):
        s.name=name;s.v=[];s.sc=[];s.f=[];s.side=side;s.bias=bias;s.kind=kind
    def add(s,x,y,d,sc=None):
        s.v.append((float(x),float(y),float(d)));s.sc.append(sc if sc else (SX+d,y));return len(s.v)-1
    def loft(s,A,B,closed=True):
        n=len(A)
        for i in range(n if closed else n-1):
            j=(i+1)%n;s.f.append((A[i],A[j],B[j],B[i]))
    def fan(s,c,R):
        for i in range(len(R)):s.f.append((c,R[i],R[(i+1)%len(R)]))
    def mirror(s,name):
        m=Part(name,s.side,s.bias,s.kind);m.v=[(-x,y,d) for x,y,d in s.v];m.sc=list(s.sc);m.f=[tuple(reversed(f)) for f in s.f];return m
def spow(v,p):return np.sign(v)*abs(v)**p
def sect(angs,w,db,df,dw,p,ys):
    """super-elliptic cross-section, angle 0 = front; ys=(back,side,front) heights"""
    o=[]
    for a in angs:
        c=cos(a);k=spow(c,2/p) if abs(c)>1e-9 else 0;x=w*spow(sin(a),2/p) if abs(sin(a))>1e-9 else 0
        o.append((x,ys[1]+(ys[2]-ys[1])*max(k,0)**1.5+(ys[0]-ys[1])*max(-k,0)**1.5,dw+(df-dw)*k if k>=0 else dw+(dw-db)*k))
    return o
def around(half):return [deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
I=lambda y,a:float(np.interp(y,[q[0] for q in a],[q[1] for q in a]))
def build0():
    P=[];X=lambda v:v-SX
    # ------------------------------------------------------------ HEAD: face, beard and hood sides in one shell, turban on top
    h=Part('head',bias=(3.0,1,1));ang=around([0,10,24,42,64,92,126])
    R=[(300,295,287,49,-2,56,58,-44),(306,302,300,51,-2,58,61,-44),(311,307,305,52,-2,58,63,-44),(316,313,310.5,52.5,-2,54,60,-44),(322,320,320,53,-2,53,66,-44),(328,327,327,54,-1,52,69,-44),
       (333,332,332.5,54.5,0,52,71,-44),(338,337,338,53.5,0,54,63,-44),(343,342,343.5,52.5,1,56,62,-44),(347,347,350,52.5,2,54,59,-43),(351,352,356,52,4,53,57,-42),(353,357,365,46,8,52,59,-30),(356,362,373,32,16,47,58,-8)]
    rg=[]
    for k,(yb,ys,yf,w,dw,df,dc,db) in enumerate(R):
        r=[]
        for i,(x,y,d) in enumerate(sect(ang,w,db,df,dw,2.15,(yb,ys,yf))):
            if abs(ang[i])<1.3:
                d+=(dc-df)*np.exp(-(x/(7. if 3<k<8 else 14.))**2)
                if k==3:d-=2.5*np.exp(-((abs(x)-19)/9)**2)
            if i in(2,3,4,10,11,12):                      # hood edge: front and side art both draw it on this column
                hx=I(yf,[(318,38),(330,36),(345,32),(358,27),(368,20),(376,12)]);hd=I(yf,[(330,25),(345,28),(360,33),(372,39)]);sg=np.sign(x);j=min(i,14-i)
                x,d={2:(sg*hx*.62,d*.8+(hd+16)*.2),3:(sg*hx,hd),4:(sg*(hx+(w-hx)*.72),(hd+dw)/2)}[j]
            r.append(h.add(x,y,d))
        rg.append(r)
    h.fan(h.add(0,285,0),rg[0])
    for a,b in zip(rg,rg[1:]):h.loft(a,b)
    h.fan(h.add(0,381,53),rg[-1]);P.append(h)
    t=Part('turban',bias=(2,1,1.8));A=around([0,26,52,78,104,130,155]);r=[]
    for yb,ys,yf,w,dw,df,db in((240,238,236,31,-3,33,-22),(251,249,247.5,45,-2,54,-44),(266,264,260,55,-2,61,-50),(278,271,268,58.5,-2,65,-59),(301,291,278,61,-2,69,-62),(320.5,312,291.5,54.5,-2,66,-52),(317,309,291,45,-2,56,-42)):
        r.append([t.add(*q) for q in sect(A,w,db,df,dw,2.1,(yb,ys,yf))])
    t.fan(t.add(0,230,-4),r[0])
    for a,b in zip(r,r[1:]):t.loft(a,b)
    P.append(t)
    n=Part('neck',bias=(1.4,1,1));A8=around([0,45,90,135]);r=[[n.add(*q) for q in sect(A8,*a)] for a in((40,-41,36,0,2.1,(335,344,372)),(51,-46,48,0,2.1,(346,352,388)),(52,-46,50,0,2.1,(362,368,403)))]
    n.loft(r[0],r[1]);n.loft(r[1],r[2]);P.append(n)
    # ------------------------------------------------------------ SCARF, BROOCH, HEADBAND TAIL
    s=Part('scarf',bias=(1.8,1,1.6),kind='shell');A=around([0,16,34,54,76,100,128,154]);r=[]
    for yb,ys,yf,w,db,df,dw in((352,354,397,50,-45,50,0),(357,355,389,56,-50,58,0),(376,366,400,75,-59,54,-6),(392,374,411,88,-66,67,-11),(402,379,418,89,-68,63,-12),(414,384,430,87,-69,69,-12),(428,389,446,85,-70,73,-12),(446,394,466,82,-69,69,-12)):
        r.append([s.add(*q) for q in sect(A,w,db,df,dw,2.1,(yb,ys,yf))])
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P.append(s)
    b=Part('tail',bias=(0,.9,2));F=(0,.18,.38,.58,.74,1);r=[]
    for ys_,x0,x1,d0,th in(([317]*6,-16,-38,-51,12),([350]*6,-18,-42,-69,18),([388]*6,-20,-49,-83,20),([450]*6,-16,-59,-94,25),([477,512,500,511,485,496],-16,-67,-103,31)):
        f=[b.add(x0+(x1-x0)*q,y,d0) for q,y in zip(F,ys_)];g=[b.add(x0+(x1-x0)*q,y+(4 if th>14 else 0),d0+th) for q,y in zip(F[::-1],ys_[::-1])];r.append(f+g)
    for a,c in zip(r,r[1:]):b.loft(a,c)
    for z in(r[0],r[-1]):b.f+=[(z[i],z[i+1],z[10-i],z[11-i]) for i in range(5)]
    P.append(b)
    # ------------------------------------------------------------ TORSO
    t=Part('torso',bias=(1.15,1,1));A=around([0,20,42,66,90,116,146])
    r=[[t.add(*q) for q in sect(A,*a)] for a in((56,-44,40,-8,2,(368,372,392)),(82,-60,50,-14,2.2,(386,388,412)),(90,-64,58,-12,2.4,(420,420,434)),(92,-66,65,-4,2.4,(455,455,458)),(94,-67,70,0,2.4,(482,482,482)),
       (89,-68,72,2,2.4,(503,503,503)),(87,-70,73,3,2.4,(524,524,524)),(92,-73,75,3,2.4,(546,546,547)),(81,-62,71,4,2.4,(559,559,562)),(82,-60,70,4,2.4,(580,580,582)),(76,-54,62,4,2.4,(593,592,596)))]
    for a,b in zip(r,r[1:]):t.loft(a,b)
    t.fan(t.add(0,362,-2),r[0]);P.append(t)
    import trimesh
    tri=lambda p:trimesh.Trimesh(np.array(p.v),[q for f in p.f for q in([f] if len(f)==3 else [(f[0],f[1],f[2]),(f[0],f[2],f[3])])],process=False)
    def hit(m,x,y,s_=1):
        L=m.ray.intersects_location([(x,y,300.*s_)],[(0,0,-s_)])[0];return (L[:,2].max() if s_>0 else L[:,2].min()) if len(L) else 0.
    mt=tri(t);b=Part('baldric',bias=(1.4,1,1.2),kind='shell')      # chest strap, right shoulder to left hip and up the back
    fr=[(-66,420),(-40,446),(-10,476),(18,502),(48,525),(74,541)];bk=[(76,540),(48,519),(20,493),(-4,464),(-30,434)];T,B=[],[]
    def strap(C,s_):
        for i,(x,y) in enumerate(C):
            a,c=C[max(i-1,0)],C[min(i+1,len(C)-1)];dv=np.array((c[0]-a[0],c[1]-a[1]),float);dv/=np.hypot(*dv);nv=np.array((dv[1],-dv[0]))*(1 if s_>0 else 1)*11.5
            if nv[1]>0:nv=-nv
            for sgn,O in((1,T),(-1,B)):
                q=(x+sgn*nv[0],y+sgn*nv[1]);z=hit(mt,q[0],q[1],s_);O.append(b.add(q[0],q[1],z+s_*(6.5 if s_>0 and -24<x<30 else 3.5)))
    strap(fr,1)
    for x,y,d in((87,547,53),(94,549,34),(96,550,2),(94,549,-34),(86,546,-55)):T.append(b.add(x-1.5,y-11.5,d));B.append(b.add(x-8,y+11,d))
    strap(bk,-1);b.loft(T,B,False);P.append(b)
    ms=tri(s);c=Part('brooch',bias=(3,.3,0));z=hit(ms,-62.,404.);nv=np.array((-.45,-.1,.88));nv/=np.linalg.norm(nv);u=np.cross((0,1.,0),nv);u/=np.linalg.norm(u);v=np.cross(nv,u);o=np.array((-62,404,z))
    r=[[c.add(*(o+nv*h_+q*(u*sin(a)+v*cos(a)))) for a in np.arange(8)*pi/4+pi/8] for q,h_ in((13.3,-3),(13.3,4),(10,5.5))];c.loft(r[0],r[1]);c.loft(r[1],r[2]);c.f.append(tuple(r[2]));P.append(c)
    # ------------------------------------------------------------ SLEEVES / BRACERS / HANDS
    def aring(p,top,bot,xc,hd,sy,n=6,flat=2.2,dc=None):
        c=(np.array(top)+bot)/2;h=(np.array(top)-bot)/2;r=[];d0=X(xc) if dc is None else dc
        for i in range(n):
            a=2*pi*i/n;k,m=cos(a),sin(a);q=c+h*(spow(k,2/flat) if abs(k)>1e-9 else 0);o=hd*(spow(m,2/flat) if abs(m)>1e-9 else 0);r.append(p.add(q[0]-CX,q[1],d0+o,(xc+o,sy)))
        return r
    out=(.61,.79);s=Part('sleeve_L',side=out)
    r=[aring(s,*q,n=8) for q in(((582,386),(584,478),1006,39,404),((622,405),(618,497),1007,41,436),((651,434),(640,513),1003,38,463),((681,459),(655,527),1001,37,485),((702,470),(664,537),1000,37,498),((718,480),(680,542),998,36,511),((722,494),(692,541),1002,31,519),((730,503),(702,545),1004,26,524))]
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P+=[s,s.mirror('sleeve_R')]
    s=Part('bracer_L',side=out);r=[aring(s,*q,n=8) for q in(((726,495),(690,543),1003,32,512),((745,515),(709,553),1006,29.5,530),((767,537),(738,567),1012,25,549),((787,557.5),(760,581),1018,22,567),((781,563),(766,576),1018,14,563))]
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P+=[s,s.mirror('bracer_R')]
    a_=Part('arm_L',side=out);r=[aring(a_,*q) for q in(((783,555),(761,578),1018,20,565,6,2.6),((804,574),(775,590),1025,28,587,6,3),((823,592),(803,609),1027,27.5,607,6,3))]
    for a,b in zip(r,r[1:]):a_.loft(a,b)
    a_.fan(a_.add(314,602,2,(1027,608)),r[-1])
    def finger(x0,x1,e0,e1,sy,L):
        rs=[]
        for t_,(T_,B_) in((0,((822,590),(803,609))),(.5,((834,617),(814,629))),(1,((838.5,643),(826,645)))):
            T_=np.array((822,590.))+(np.array(T_,float)-(822,590))*L;B_=np.array((803,609.))+(np.array(B_,float)-(803,609))*L;c0=x0+(e0-x0)*t_;c1=x1+(e1-x1)*t_;yy=604+(sy-604)*t_
            rs.append([a_.add(q[0]-CX,q[1],X(z),(z,yy)) for q,z in((T_,c0),(T_,c1),(B_,c1),(B_,c0))])
        a_.loft(rs[0],rs[1]);a_.loft(rs[1],rs[2]);a_.f.append(tuple(rs[2]))
    finger(999,1012,1001,1012,638,.92);finger(1013,1027,1014,1026,645,.98);finger(1028,1041,1030,1042,647,1);finger(1042,1054,1046,1058,640,.93)
    q0=[a_.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((764,570,1026,578),(799,594,1030,582),(803,583,1049,584),(773,563,1043,580))];q1=[a_.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((777,626,1054,618),(790,621,1056,618),(789,619,1069,621),(777,624,1067,621))]
    a_.loft(q0,q1);a_.f.append(tuple(q1));P+=[a_,a_.mirror('arm_R')]
    # ------------------------------------------------------------ SHOULDER LEATHER
    p=Part('pad_L',kind='cap',bias=(2,.8,2));G=[((64,422,-64),(90,431,-66),(110,425,-62)),((72,392,-56),(100,396,-56),(122,407,-50)),((78,374,-20),(103,380,-20),(129.5,388,-20)),((72,392,14),(100,396,16),(122,407,10)),((64,422,33),(90,431,36),(110,425,31))]
    r=[[p.add(*q) for q in o] for o in G]
    for a,b in zip(r,r[1:]):p.loft(a,b,False)
    P+=[p,p.mirror('pad_R')]
    # ------------------------------------------------------------ BELT, SASH KNOT, POUCHES
    b=Part('belt',bias=(1.2,1,1));A16=around([0,20,42,66,90,114,138,160]);r=[]
    for o,yb,ys,yf in((0,578,572.5,582),(4,578,572.5,582),(4,600,592.5,603),(0,600,592.5,603)):
        r.append([b.add(x,y-(x*.055 if d>0 else 0),d) for x,y,d in sect(A16,82.5+o,-61-o,69+o*.7,4,2.35,(yb,ys,yf))])
    for a,c in zip(r,r[1:]):b.loft(a,c)
    P.append(b)
    k=Part('knot',bias=(2,1,0))
    def slab(q):
        f=[k.add(*v) for v in q];g_=[k.add(x*.98,y,d-6) for x,y,d in q];k.f.append(tuple(f));k.loft(f,g_)
        k.f.append(tuple(g_))
    slab([(-62,580,72),(-49,575,76),(-30,581,77),(-32,606,78),(-46,609,78),(-61,601,73)])
    slab([(-60,597,74),(-46,602,77),(-47,650,79),(-68,645,75)]);slab([(-68,645,75),(-47,650,79),(-50,693,78),(-63,690,75),(-66,676,74),(-77,683,72)])
    slab([(-47,604,78),(-32,604,78),(-29,655,78),(-51,655,78)]);slab([(-51,655,78),(-29,655,78),(-28,717,79),(-40,708,78),(-54,712,77)]);P.append(k)
    def pouch(name,rows,n1,flap,bias):
        n1=np.array(n1,float);n1/=np.hypot(*n1);nn=np.array((-n1[1],n1[0]))*(1 if n1[0]>0 else -1);p=Part(name,bias=bias)
        if nn@np.array((np.sign(rows[0][1]),.2))<0:nn=-nn
        def pr(y,x1,d1,W,T,o=0,dy=(0,0)):
            P1=np.array((x1,d1),float)+nn*o;P2=P1+n1*W;return [p.add(q[0],y+e,q[1]) for q,e in((P1-nn*T,dy[0]),(P1,dy[0]),(P2,dy[1]),(P2-nn*T,dy[1]))]
        r=[pr(*q) for q in rows];p.f+=[tuple(r[0]),tuple(r[-1])]
        for a,c in zip(r,r[1:]):p.loft(a,c)
        f=[pr(*q[:4],0,2.5,*q[4:])[1:3] for q in flap];
        for a,c in zip(f,f[1:]):p.loft(a,c,False)
        return p
    P.append(pouch('pouch_big',[(595,60,73,50,22,0,(3,-4)),(604,62,74,53,24,0,(2,-3)),(644,68,78,52,26,0,(2,-2)),(660,70,76,45,22,0,(3,-3))],(.88,-.47),[(594,59.5,73,51,(3,-4)),(604,61.5,74,54,(2,-3)),(629,66,77,53,(-2,-2))],(1.6,0,1)))
    P.append(pouch('pouch_small',[(594,-102,-14,38,20,0,(0,0)),(602,-107,-16,42,24,0,(0,0)),(642,-118,-16,42,30,0,(0,0)),(657,-108,-13,36,18,0,(0,0))],(0,1),[(593,-102,-14,39,(0,0)),(602,-107,-16,43,(0,0)),(621,-112.5,-16,43,(0,0))],(1.4,0,1)))
    # ------------------------------------------------------------ COAT, FRONT PANELS, TORN UNDERSKIRT
    A=[48,72,95,125,153];A=[deg(a) for a in A];rows=[]
    def cloth(p,spec,upto=None):
        rows=[]
        for w,db,df,dw,yb,ys,yf,xe,ye in spec:
            hf=[(xe,ye,df)]+sect(A[:upto] if upto else A,w,db,df,dw,2.35,(yb,ys,yf))
            rows.append(hf)
        return rows
    c=Part('coat',bias=(1.2,1,1),kind='shell')
    sp=[(83,-57,68,4,588,588,592,30,592),(88,-67,70,4,620,620,620,33,622),(100,-78,71,2,660,660,660,38,664),(111,-81,72,0,705,705,708,43,712),(121,-89,73,-2,747,745,752,46,760),(131,-97,74,-4,808,783,806,50.5,816)]
    for hf,s_ in zip(cloth(c,sp),sp):
        full=hf+[(0,s_[4],s_[1])]+[(-x,y,d) for x,y,d in hf[::-1]];rows.append([c.add(*q) for q in full])
    for a,b in zip(rows,rows[1:]):c.loft(a,b,False)
    P.append(c)
    for sg,nm in((1,'under_L'),(-1,'under_R')):
        u=Part(nm,bias=(1,.3,0),kind='shell');rows=[]
        for a in([(44,752,66),(88,745,47),(114,738,16),(118,736,-16)],[(49,816,69),(92,802,51),(121,787,18),(125,785,-16)],[(52.5,846,70),(95,831,50),(124,812,18),(122,800,-14)]):rows.append([u.add(sg*x,y,d) for x,y,d in a])
        for a,b in zip(rows,rows[1:]):u.loft(a,b,False)
        P.append(u)
    p=Part('panel',bias=(1,0,0),kind='front')
    for q in([(-34,588,64),(7,588,64),(3,640,63),(-38,650,63)],[(-38,650,63),(3,640,63),(-20,768,61),(-42,760,61)],[(7,588,64.5),(36,588,64.5),(40,650,63.5),(7,640,63.5)],[(7,640,63.5),(40,650,63.5),(43,760,61),(20,768,61)]):p.f.append(tuple(p.add(*v) for v in q))
    P.append(p)
    # ------------------------------------------------------------ TROUSERS, CUFFS, WRAPS, SHOES
    p=Part('pelvis',bias=(1,1,1));r=[[p.add(*q) for q in sect(around([0,45,90,135]),*a)] for a in((76,-48,54,4,2.2,(592,592,592)),(84,-54,52,2,2.2,(690,690,690)))];p.loft(r[0],r[1]);p.f.append(tuple(r[-1]));P.append(p)
    def tube(name,spec,nn=8,p_=2.3):
        l=Part(name);r=[];An=around([0,45,90,135])
        for y,xi,xo,x0,x1,*yf in spec:
            db,df=X(x0),X(x1);r.append([l.add((xi+xo)/2+(xo-xi)/2*x,yy,d) for x,yy,d in sect(An,1,db,df,(db+df)/2,p_,(y,y,yf[0] if yf else y))])
        for a,b in zip(r,r[1:]):l.loft(a,b)
        return l,r
    l,_=tube('leg_L',[(640,3,80,980,1068),(720,6,98,972,1072),(790,13,111,966,1073),(807,14,113,969,1073),(823,20.5,113,962,1072),(842,18,119,955,1060),(851,17,112,961,1059,853),(867,37,103,970,1041,871)]);P+=[l,l.mirror('leg_R')]
    l,_=tube('fold_L',[(862,35.5,105,967.5,1042,868),(891,37,107,964,1039,900),(890,44,99,972,1030,897)],p_=2.5);P+=[l,l.mirror('fold_R')]
    l,_=tube('wrap_L',[(888,39,103.5,966,1036,893),(912,45,101,971,1033),(935,50,99.5,975,1030),(951,52.5,99,976,1029),(969,50.5,104,972.5,1034,968),(968,56,98,980,1026,975)]);P+=[l,l.mirror('wrap_R')]
    b=Part('boot_L');rs=[]
    for z,yt,ti,to,xi,xo,ys in((970,973,60,94,51.5,104,1006),(990,967,56,100,51,109,1006),(1029,966,56,100,51.5,119,1006),(1046,979,58,107,53,125,1006),(1066,988,62,115,56,129.5,1006),(1090,994,70,120,63,130,1007),(1097,1007,73,118,70,128,1010)):
        rs.append([b.add(*q) for q in((xi,1019,X(z)),(xi,ys,X(z)),(ti,yt,X(z)),(to,yt,X(z)),(xo,ys,X(z)),(xo,1019,X(z)))])
    for a,c in zip(rs,rs[1:]):b.loft(a,c)
    b.f+=[tuple(rs[0]),tuple(rs[-1])];P+=[b,b.mirror('boot_R')]
    return P
def coords(p,n):
    v=np.array(p.v);q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.array(p.sc,float)
    return (q-VO[n])*K
def inview(p,n):return not(n=='side' and (p.name in('pouch_big','pouch_small','panel') or p.name[:5]=='under' or p.name.endswith('_L')))
def sil(P,n):
    r=np.zeros(MASK[n].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f:cv2.fillPoly(r,[np.round(q[list(f)]*16).astype(np.int32)],1,shift=4)
    return r>0
def cont(m):
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5);return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=5,lim=9):
    """pull silhouette vertices onto the painted outline"""
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in VO:
            tgt=cont(MASK[n]);tt=cKDTree(tgt);src=cKDTree(cont(sil(P,n)))
            for p in P:
                if not inview(p,n) or p.name in('brooch','baldric','panel','pelvis','neck'):continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2 or (p.name[:3]=='leg' and p.v[i][1]<780) or (p.name[:3]=='sle' and i>=len(p.v)-8) or (p.name[:3]=='bra' and i>=len(p.v)-8):continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<lim:mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            arm=p.name[:3] in('arm','sle','bra')
            for i in range(len(p.v)):
                m=mv.get((id(p),i))
                if not m:continue
                x,y,d=p.v[i];sx,sy=p.sc[i];fb=[(dl[0]*(1 if n=='front' else -1),dl[1]) for n,dl in m if n!='side'];sd=[dl for n,dl in m if n=='side']
                if fb:a=np.mean(fb,0)*.6;x+=a[0];y+=a[1]
                if sd:
                    d+=sd[0][0]*.6;sx+=sd[0][0]*.6
                    if arm:sy+=sd[0][1]*.6
                    elif not fb:y+=sd[0][1]*.4
                p.v[i]=(x,y,d);p.sc[i]=(sx,sy) if arm else (SX+d,y)
    return P
def build():
    P=snap(build0());D={p.name:p for p in P}
    for k in('sleeve','bracer','arm','pad','leg','fold','wrap','boot'):
        L,R=D[k+'_L'],D[k+'_R']
        for i in range(len(L.v)):
            x=(L.v[i][0]-R.v[i][0])/2;y=(L.v[i][1]+R.v[i][1])/2;d=R.v[i][2];L.v[i]=(x,y,d);R.v[i]=(-x,y,d);L.sc[i]=R.sc[i]
        R.f=[t for f in R.f for t in([f] if len(f)==3 else [(f[0],f[a],f[a+1]) for a in range(1,len(f)-1)])];L.f=[tuple(reversed(t)) for t in R.f]
    return P
def build_tiny():
    """the sheet's own spec: about 170 triangles, one flat colour per triangle"""
    P=[]
    def ring(p,n,w,db,df,ys,rot=0,cx=0,dw=None):
        return [p.add(cx+x,y,d) for x,y,d in sect([2*pi*(i+rot)/n for i in range(n)],w,db,df,(db+df)/2 if dw is None else dw,2,ys)]
    h=Part('head');r=[ring(h,5,54,-46,60,(300,300,290),.5),ring(h,5,56,-46,62,(345,345,345),.5)];h.loft(*r);h.fan(h.add(0,381,52),r[1]);P.append(h)
    t=Part('turban');r=[ring(t,5,50,-50,60,(250,250,246),.5),ring(t,5,68,-64,74,(312,308,294),.5)];t.fan(t.add(0,229,0),r[0]);t.loft(*r);t.fan(t.add(0,300,0),r[1][::-1]);P.append(t)
    s=Part('scarf');r=[ring(s,6,50,-46,54,(350,352,380)),ring(s,6,100,-90,76,(442,384,467))];s.loft(*r);s.fan(s.add(0,362,0),r[0]);P.append(s)
    t=Part('torso');r=[ring(t,6,84,-46,40,(384,388,404),.5),ring(t,6,96,-64,78,(590,590,592),.5)];t.loft(r[0],r[1]);P.append(t)
    c=Part('coat',kind='shell');T=[(30,590,74),(84,590,20),(60,590,-56),(-60,590,-56),(-84,590,20),(-30,590,74)];B=[(50,816,76),(131,783,8),(84,800,-92),(-84,800,-92),(-131,783,8),(-50,816,76)]
    a=[c.add(*q) for q in T];b=[c.add(*q) for q in B];c.loft(a,b,False);P.append(c)
    l=Part('leg_L');r=[ring(l,4,36,-38,36,(600,600,600),.5,40),ring(l,4,66,-74,46,(842,842,842),.5,68),ring(l,4,36,-54,8,(968,968,968),.5,76)];l.loft(r[0],r[1]);l.loft(r[1],r[2]);P+=[l,l.mirror('leg_R')]
    b=Part('boot_L');q=[b.add(*v) for v in((52,955,-54),(100,955,-54),(51,1019,-55),(108,1019,-55),(76,955,10),(60,1019,71),(129,1019,71),(94,994,66))]
    b.f+=[(q[0],q[2],q[3],q[1]),(q[0],q[4],q[2]),(q[2],q[4],q[7]),(q[2],q[7],q[5]),(q[1],q[3],q[4]),(q[3],q[7],q[4]),(q[3],q[6],q[7]),(q[5],q[7],q[6])];P+=[b,b.mirror('boot_R')]
    a=Part('arm_L',side=(.61,.79));O=lambda x,y,d,dy:a.add(x-CX,y,d,(SX+d,dy))
    r=[[O(596,380,-18,390),O(602,476,-54,440),O(602,476,22,440)],[O(722,490,-22,512),O(690,543,-50,512),O(690,543,6,512)],[O(787,557,-6,566),O(760,581,-24,566),O(760,581,12,566)]]
    a.loft(r[0],r[1]);a.loft(r[1],r[2]);a.fan(O(838,645,2,645),r[2]);P+=[a,a.mirror('arm_R')]
    p=Part('pad_L',kind='cap');v=[p.add(*q) for q in((70,371,-20),(130,387,-20),(108,428,36),(66,424,36),(108,428,-68),(66,424,-68))];p.f+=[(v[0],v[1],v[2],v[3]),(v[1],v[0],v[5],v[4])];P+=[p,p.mirror('pad_R')]
    b=Part('tail',kind='lining');v=[b.add(*q) for q in((-16,318,-54),(-40,318,-54),(-62,505,-92),(-16,505,-92))];b.f+=[tuple(v)];P.append(b)
    return P
