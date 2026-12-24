"""Asymmetrical deer-skull deity - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = his left | y: sheet Y (down, ground=1019.5) | d: depth, + = forward (side-view X - 1010)"""
import os,cv2,numpy as np
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=1.344;CX=469.5;BX=1593.5;SX=1010.;VO={'front':(165,182),'side':(862,182),'back':(1290,182),'sideL':(862,182)};DRAWN=('front','side','back')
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
X=lambda v:v-SX
F_=lambda q:(q[0]-CX,)+tuple(q[1:])
def tube(p,path,n=6,cap=True):
    """round limb along [(x,y,d,r)...] with parallel-transported rings"""
    P=np.array([q[:3] for q in path],float);R=[q[3] for q in path];u=None;rs=[]
    for i in range(len(P)):
        t=P[min(i+1,len(P)-1)]-P[max(i-1,0)];t/=np.linalg.norm(t)
        if u is None:u=np.cross(t,(0,0,1.) if abs(t[2])<.9 else (1.,0,0))
        u=u-t*(u@t);u/=np.linalg.norm(u);v=np.cross(t,u)
        if R[i]<=0:rs.append(p.add(*P[i]));continue
        rs.append([p.add(*(P[i]+R[i]*(u*cos(a)+v*sin(a)))) for a in np.arange(n)*2*pi/n+pi/n])
    for a,b in zip(rs,rs[1:]):
        if isinstance(b,int):p.fan(b,a)
        else:p.loft(a,b)
    if cap:p.f.append(tuple(rs[0]))
    return rs
def lathe(p,x,d,pr,n=8):
    """[(radius,y)...] turned about a vertical axis"""
    rs=[p.add(x,y,d) if r<=0 else [p.add(x+r*sin(a),y,d+r*cos(a)) for a in np.arange(n)*2*pi/n] for r,y in pr]
    for a,b in zip(rs,rs[1:]):
        if isinstance(a,int):p.fan(a,b)
        elif isinstance(b,int):p.fan(b,a)
        else:p.loft(a,b)
    for r in(rs[0],rs[-1]):
        if not isinstance(r,int):p.f.append(tuple(r))
def slab(p,rows,th):
    """thin cloth: rows of points, real front and back faces so each gets its own drawing"""
    A=[[p.add(*q) for q in r] for r in rows];B=[[p.add(q[0],q[1],q[2]-th) for q in r] for r in rows]
    for a,b,c,d in zip(A,A[1:],B,B[1:]):      # same diagonal front and back, or a twisted cloth would cut through itself
        for i in range(len(a)-1):j=i+1;p.f+=[(a[i],a[j],b[j]),(a[i],b[j],b[i]),(c[i],d[j],c[j]),(c[i],d[i],d[j])]
    rim=A[0]+[r[-1] for r in A[1:-1]]+A[-1][::-1]+[r[0] for r in A[1:-1]][::-1];rb=B[0]+[r[-1] for r in B[1:-1]]+B[-1][::-1]+[r[0] for r in B[1:-1]][::-1];p.loft(rim,rb)
def tuft(p,c,tip,w,dr=(0,1.)):
    """fur spike: base centre c, tip, half width w across the direction in the drawing plane"""
    c=np.array(c,float);t=np.array(tip,float);a=t-c;a/=np.linalg.norm(a);n=np.cross(a,(0,0,1.) if abs(a[2])<.7 else (1.,0,0));n/=np.linalg.norm(n);m=np.cross(a,n)
    r=[p.add(*(c+n*w)),p.add(*(c-m*w*.6)),p.add(*(c-n*w)),p.add(*(c+m*w*.6))];p.fan(p.add(*t),r)
def build0():
    P=[]
    # ------------------------------------------------------------ HALO (floats behind the head, side view X 915)
    h=Part('halo',bias=(1,1,1));dh=-95;n=16;A=(np.arange(n))*2*pi/n;C=(0,301.5);rs=[]
    for r,d in((66.5,0),(61,4.5),(55,0),(61,-4.5)):rs.append([h.add(C[0]+r*.955*sin(a),C[1]-r*cos(a),dh+d) for a in A])
    for i in range(4):h.loft(rs[i],rs[(i+1)%4])
    for a_,b_,c_ in(((469.5,191),(461.5,229),(477.5,229)),((437,219),(439,236.5),(446.5,232)),((403,229),(418,254),(427,244.5)),((389.5,265),(404.5,276),(407.5,267)),((372,299),(400.5,293),(400.5,305.5)),((404,369),(417,347.5),(425.5,356)),((469.5,407),(461,373),(478,373))):
        for s in((1,) if abs(a_[0]-CX)<1 else (1,-1)):
            t,u,v=[(s*(q[0]-CX),q[1]) for q in(a_,b_,c_)];m=((t[0]+u[0]*2+v[0]*2)/5,(t[1]+u[1]*2+v[1]*2)/5);i=[h.add(*q,dh) for q in(t,u,v)];f=h.add(*m,dh+4);b=h.add(*m,dh-4)
            for x,y in((0,1),(1,2),(2,0)):h.f+=[(i[x],i[y],f),(i[y],i[x],b)]
    P.append(h)
    # ------------------------------------------------------------ ANTLERS (his right = the near antler of the side view)
    for s,nm in((1,'antler_L'),(-1,'antler_R')):
        L=s>0;p=Part(nm);z=lambda *q:[(s*x,y,X(d),r) for x,y,d,r in q]
        tube(p,z((29,341,1027,10.5),(41,326,1017,10.5),(56,316,1002,9.5),(76,309,985,9),(98,303,973,8.5),(116,297,966,8),(127,287,968,7.5),(126,274,979,7.5),(114,265,992,6.6),(98,254,1000 if L else 1006,5.4),(85,242,997 if L else 1014,3.5),(73,229 if not L else 226,998 if L else 1021,0)))
        tube(p,z((90,305,968,5),(101,287,955,7.5),(108,268,942,7.5),(110,248,933,6.5),(109,232,932,5.8),(103,213,938,4.5),(95,201,943,3),(85.5,191,948,0)))
        tube(p,z((108,286,946,4.5),(116,274,926,6),(126,259,908,5.8),(133,243,898,4.8),(130,229,897,3.2),(126.5,215,896,0)))
        tube(p,z((44,328,1022,6),(36.5,315,1042,8),(34.5,299,1054 if not L else 1064,6),(33.5,284,1055 if not L else 1066,3.5),(30.5,273 if not L else 280,1053 if not L else 1066,0)))
        P.append(p)
    # ------------------------------------------------------------ BELLS AND CHARMS
    for s,nm in((1,'charm_L'),(-1,'charm_R')):
        c=Part(nm);dq=X(964)
        lathe(c,s*102.5,dq,[(1.4,303),(1.4,326),(3.8,329),(3.8,332),(1.6,335),(2.5,340),(7,343.5),(8.5,350),(9,357),(12,363),(11.5,367),(4,367),(3.2,371)],6)
        lathe(c,s*120.5,X(958),[(1.2,300),(1.2,309),(1.2,313),(4.6,322),(0,335.5)],4)
        lathe(c,s*71,X(966 if s<0 else 980),[(1.4,334),(2,345),(3.8,350),(3.8,353),(2,357),(5.2,361),(5.2,376),(0,390)],6)
        for A_,B_ in(((102,312,964,1.7),(94,328,968,1.7)),((94,328,968,1.7),(83,337,974,1.7)),((83,337,974,1.7),(71,339,980,1.7)),((71,339,980,1.7),(60,335,990,1.7)),((60,335,990,1.7),(50,326,1004,1.7))):tube(c,[(s*q[0],q[1],X(q[2]),q[3]) for q in(A_,B_)],4)
        tube(c,[(s*96,303,X(972),11.3),(s*101,302.5,X(970),11.3)],6);tube(c,[(s*67.5,312,X(991),11.6),(s*73,310.5,X(988),11.6)],6);P.append(c)
    # ------------------------------------------------------------ HUMAN FACE (full head; the skull covers the left half)
    f=Part('face',bias=(3,1.15,0));ang=around([0,9,20,34,50,70,95,130]);rg=[]
    for yb,ys,yf,w,dw,df,dc in((344,344,346,24,8,30,30),(356,355,354,29,6,38,38),(368,367,366,31,5,44,45),(375,374,374,31,5,47,51),(382,381,381,31,5,43,52),(390,389,389,30.5,6,46,55),(399,398,398,30,6,46,58),(404,404,404.5,29.5,7,46,60.5),(409,409,409,28.5,8,46,55),(414,415,415,26,10,46,55),(420,421,421,22,14,46,53),(426,428,428,16.5,19,44,52),(429,431,432,9,26,40,47)):
        r=[]
        for x,y,d in sect(ang,w,-25,df,dw,2.25,(yb,ys,yf)):
            if d>dw+3:d+=(dc-df)*np.exp(-(x/(4.2 if 380<y<406 else 11.))**2)
            r.append(f.add(x,y,d))
        rg.append(r)
    f.f.append(tuple(rg[0]))
    for a,b in zip(rg,rg[1:]):f.loft(a,b)
    f.f.append(tuple(rg[-1]));f.v=[(2+(x-2)*.55,y,d-5*(d>30)) if x>4 else (x,y,d) for x,y,d in f.v]
    tube(f,[(-6,424,24,16),(-6,455,14,19)],8);P.append(f)
    e=Part('ear',bias=(1,1,0));A=[(-31,384,9),(-33,380,2),(-36.5,380.5,-1),(-37.5,388,-1.5),(-35.5,396,2),(-31.5,404,8)];B=[(-27,384,9),(-27,379,-1),(-27,379,-4),(-28,388,-6),(-28,396,-2),(-27,404,6)];a=[e.add(*q) for q in A];b=[e.add(*q) for q in B];e.loft(a,b);e.f+=[tuple(a),tuple(b)];P.append(e)
    # ------------------------------------------------------------ SKULL MASK
    c=Part('skull',bias=(1.5,1,1.2),kind='closed');A=[deg(q) for q in(0,14,30,48,68,90,115,145,180,-145,-115,-90,-68,-48,-30,-14)]
    def ring(w,db,df,dw,p_,yy):return [c.add(x*(.97 if x<0 else 1),y,d) for (x,_,d),y in zip(sect(A,w,db,df,dw,p_,(0,0,0)),yy)]
    r=[ring(17,-14,25,4,2.2,[331.5]*3+[332]*3+[334]*5+[332]*3+[331.5]*2),ring(31,-20,40,4,2.4,[341]*3+[342,343,344,345,344,343,344,345,344,343,342]+[341]*2),
       ring(34.5,-23,50,3,2.5,[352]*3+[354,356,359,362,362,360,362,362,359,356,353,351,351]),
       ring(37,-21,58,3,2.5,[367,367,368,370,374,378,382,384,382,384,382,377,369,357,354,362])]
    c.fan(c.add(0,331,6),r[0])
    for a,b in zip(r,r[1:]):c.loft(a,b)
    inn=ring(33,-18,53,3,2.5,[367,367,368,370,374,378,381,383,381,383,381,376,369,358,355,362]);c.loft(r[-1],inn)
    M0=[[(0,346,46),(18,346,42),(33,350,26),(34,354,22),(33,360,18),(0,360,20)],[(1,380,74),(19,381,58),(37.5,384,33),(38.5,387,27),(36,391,21),(1,390,22)]]      # brow and eye socket: the facet runs through the eye of both drawings
    # half muzzle: horizontal-ish slices, medial edge first
    M=[(0,362,57,38,372,25),(1,379,73,38.5,390,22),(4,395,88,31,407,25),(8.5,410,100,27.5,419,28),(11,424,107,21,430,48),(8,438,110,15,437,86),(3.5,452,113,6,449,105)];rs=[]
    for m,yf,df,l,yb,db in M:
        w=l-m;rs.append([c.add(*q) for q in M0[len(rs)]] if len(rs)<2 else [c.add(*q) for q in((m,yf,df),(m+w*.45,yf,df-w*.06),(l-w*.12,yf*.7+yb*.3,df*.72+db*.28),(l,yf*.4+yb*.6,df*.4+db*.6),(l-w*.15,yb,db),(m,yb-1,db+2))])
    for a,b in zip(rs,rs[1:]):c.loft(a,b)
    c.f+=[tuple(rs[0]),tuple(rs[-1])];c.noline=set(rs[0]);P.append(c)
    # ------------------------------------------------------------ FUR MANE
    m=Part('mane',bias=(1.2,1,1.2));A=around([0,14,29,45,62,80,99,120,142,161]);rs=[]
    for i,(yb,ys,yf,w,db,df,dw) in enumerate(((350,352,352,26,-28,-20,-24),(362,366,366,37,-44,-10,-26),(378,382,382,47,-62,-2,-30),(394,399,400,54,-74,6,-34),(411,417,416,63,-86,16,-34),(428,430,430,66,-95,32,-30),(446,443,443,62,-103,53,-25),(464,456,458,57,-106,65,-20),(482,470,475,49,-107,71,-16),(500,482,491,40,-106,72,-14),(516,490,504,24,-103,71,-14))):
        r=[]
        for q,(x,y,d) in enumerate(sect(A,w,db,df,dw,2.5 if i<6 else 2.1,(yb,ys,yf))):
            if x>4:d+=(0,8,27,27,20,8,0,0,0,0,0)[i]*np.sqrt(np.clip((d-dw)/(df-dw),0,1))      # fur closes the gap behind the skull's jaw
            z=1.035 if (q+i)%2 else .975;r.append(m.add(x*z,y+(3 if (q+i)%2 else -1.5),dw+(d-dw)*z))
        rs.append(r)
    m.fan(m.add(0,346,-24),rs[0])
    for a,b in zip(rs,rs[1:]):m.loft(a,b)
    m.fan(m.add(0,517,-10),rs[-1])
    m.f.pop()if False else None
    for s in(1,-1):
        for a,b,w in(((41,372,-20),(50,373.5,-22),5),((49,390,-26),(61.5,398,-28),7),((60,411,-30),(73,420.5,-32),7),((58,437,-20),(62,453,-20),6)):tuft(m,(s*a[0],)+a[1:],(s*b[0],)+b[1:],w)
        for a,b,w in(((s*14,384,-62),(s*12,387,-75),7),((s*16,412,-84),(s*13,422,-96),8),((s*18,447,-100),(s*14,463,-108),8),((s*18,482,-104),(s*13,499,-108),7)):tuft(m,a,b,w)
    tuft(m,(0,496,68),(0,517.5,72),13);tuft(m,(0,510,-98),(0,531,-88),15);P.append(m)
    # ------------------------------------------------------------ TORSO
    t=Part('torso',bias=(1.2,1,1.2));A=around([0,16,34,54,76,98,122,150])
    r=[[t.add(*q) for q in sect(A,*a)] for a in((52,-60,34,-14,2.2,(448,450,466)),(80,-76,54,-14,2.3,(478,476,486)),(82,-76,66,-10,2.4,(505,504,508)),(77,-72,71,-6,2.4,(530,530,530)),(72,-66,71,-2,2.4,(556,556,556)),(68,-59,70,3,2.4,(580,580,580)),(69,-53,69,6,2.4,(603,601,606)),(66,-48,62,6,2.4,(626,626,626)))]
    t.f.append(tuple(r[0]))
    for a,b in zip(r,r[1:]):t.loft(a,b)
    P.append(t)
    # ------------------------------------------------------------ SHOULDER CAPELET, PAULDRON, FUR SHOULDER, BROOCHES
    for s,nm in((1,'capelet_L'),(-1,'capelet_R')):
        c=Part(nm,kind='cap',bias=(1.6,1,1.6));bk=[(46,452,-84),(66,470,-84),(80,500,-78)] if s>0 else [(46,452,-84),(56,470,-83),(50,492,-80)]
        bm=[(60,442,-72),(96,462,-74),(112,492,-70)] if s>0 else [(60,440,-72),(82,460,-73),(92,479,-68)]
        rows=[[(46,476,50),(52,480,46),(57.5,484,40)],[(60,452,34),(80,462,33),(95,474,29)],[(68,434,8),(94,444,8),(118,458,8)],[(68,428,-24),(98,431.5,-26),(130.5,446,-27)],[(66,432,-50),(98,440,-54),(124,456,-54)],bm,bk]
        r=[[c.add(s*x,y,d) for x,y,d in q] for q in rows]
        for a,b in zip(r,r[1:]):c.loft(a,b,False)
        P.append(c)
        b=Part('brooch'+nm[-2:],bias=(3,.6,0));nv=np.array((s*.22,-.12,.96));nv/=np.linalg.norm(nv);u=np.cross((0,1.,0),nv);u/=np.linalg.norm(u);v=np.cross(nv,u);o=np.array((s*57.2,483.3,44.))
        r=[[b.add(*(o+nv*h_+q*(u*sin(a)+v*cos(a)))) for a in np.arange(8)*pi/4+pi/8] for q,h_ in((13.4,-7),(13.4,3),(10,5.5))];b.loft(r[0],r[1]);b.loft(r[1],r[2]);b.f+=[tuple(r[2]),tuple(r[0])];P.append(b)
    c=Part('pauldron',kind='cap',bias=(1.6,1,1.6));G=[[(60,464,20),(66,480,28),(72,489,27)],[(92,455,16),(112,472,20),(122,490.5,20)],[(108,452,-2),(134,470,-4),(144,494,-6)],[(112,451,-26),(139,471,-28),(151,491,-30)],[(108,452,-48),(134,471,-54),(144,491,-56)],[(92,456,-64),(112,474,-70),(122,489,-72)],[(60,464,-70),(66,480,-76),(82,485,-76)]]
    r=[[c.add(-x,y,d) for x,y,d in q] for q in G]
    for a,b in zip(r,r[1:]):c.loft(a,b,False)
    P.append(c)
    c=Part('furpad',kind='cap',bias=(1.6,1,1.6));G=[[(60,466,20),(76,480,30),(88,492,28)],[(94,455,18),(118,474,24),(118,503,24)],[(112,452,0),(138,474,-2),(140,511,-2)],[(118,451,-26),(144,472,-28),(152,498,-28)],[(112,452,-50),(138,474,-56),(140,510,-55)],[(94,456,-66),(116,476,-74),(116,505,-74)],[(56,466,-74),(72,484,-80),(88,506,-78)]]
    r=[[c.add(*q) for q in g] for g in G]
    for a,b in zip(r,r[1:]):c.loft(a,b,False)
    for a,b in(((128,461,-28),(146.5,469,-28)),((142,480,-28),(154,494,-28)),((138,498,-26),(148,507.5,-26)),((112,500,-4),(118,512,-4))):tuft(c,a,b,6)
    P.append(c)
    # ------------------------------------------------------------ STOLES (hang in front, blow outwards; the side view does not draw them)
    for s,nm in((1,'stole_L'),(-1,'stole_R')):
        c=Part(nm,bias=(1,0,1));R=[(478,386,408,38),(500,390,411,44),(525,385,407,47),(550,379.5,403.5,47),(575,372,398,46),(600,361,386,42),(622,344,374,36),(645,321,357,28),(668,303,340.5,20),(690,290,326.5,12),(712,278.5,315.5,6),(735,270,308,2)]
        rows=[[((x-CX)*-s,y,d) for x in(a,(a+b)/2,b)] for y,a,b,d in R]+[[((264-CX)*-s,754,0),((281-CX)*-s,750,0),((304.5-CX)*-s,753,0)]];slab(c,rows,2.5)
        A=[c.add((x-CX)*-s,y,d) for d in(0,-2.5) for x,y in((281,750),(304.5,753),(299.5,786.5))];c.f+=[(A[0],A[1],A[2]),(A[5],A[4],A[3])]+[(A[i],A[j],A[j+3],A[i+3]) for i,j in((1,2),(2,0))];P.append(c)
    # ------------------------------------------------------------ BELT AND BUCKLE
    b=Part('belt',bias=(1.2,1,1.2));A=around([0,18,38,60,84,108,132,156]);r=[]
    for w,db,df,yb,ys,yf in((68,-48,64,601,600,604),(75.5,-53,71,600,599,604),(74,-52,70,612,612,614),(76,-54,72,613,613,616),(76,-54,72,635,636,642),(75,-53,71,636,637,643),(77.5,-55,73,647,647,656),(70,-48,64,647,647,655)):r.append([b.add(*q) for q in sect(A,w,db,df,6,2.35,(yb,ys,yf))])
    for a,c in zip(r,r[1:]):b.loft(a,c)
    P.append(b);k=Part('buckle',bias=(3,.8,0));q=lambda sc,d:[k.add(0,632-32*sc,d),k.add(28.5*sc,632,d-2),k.add(0,632+32*sc,d),k.add(-28.5*sc,632,d-2)]
    a,b,c=q(1,66),q(1,72),q(.42,77);k.loft(a,b);k.loft(b,c);k.fan(k.add(0,630,79),c);k.f.append(tuple(a));P.append(k)
    # ------------------------------------------------------------ SKIRT (his right), FUR SKIRT (his left), TABARD, POUCH
    def cloth(nm,cols,ts=(0,.33,.66,1),bias=(1.2,1,1.2),bulge=1.):
        c=Part(nm,kind='shell',bias=bias);r=[[c.add(a[0]+(b[0]-a[0])*t**bulge,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t**bulge) for a,b in cols] for t in ts]
        for a,b in zip(r,r[1:]):c.loft(a,b,False)
        P.append(c);return c
    cloth('underskirt',[((-60.16,645,-25.8),(-108,832,-22)),((-50.76,645,-36.12),(-106,836,-52)),((-26.32,645,-40.42),(-58,866,-66)),((1.88,645,-42.14),(2,897,-72))])
    cloth('skirt',[((-7.52,645,62.7),(-8,700,66)),((-31.96,645,60.8),(-41,740,64)),((-50.76,645,51.3),(-74,757,50)),((-65.8,645,26.6),(-101,774,26)),((-70.5,645,3.8),(-109,790,-4)),((-65.8,645,-22.36),(-107,795,-44)),((-45.12,645,-41.28),(-66,764,-68)),((-20.68,645,-45.58),(-32,738,-73)),((0.94,645,-46.44),(2,716,-75))])
    fs=cloth('furskirt',[((7.52,645,62.7),(26,738,64)),((31.96,645,60.8),(48,752,63)),((50.76,645,51.3),(76,768,50)),((65.8,645,26.6),(98,776,28)),((70.5,645,3.8),(109,780,-4)),((65.8,645,-22.36),(108,778,-42)),((45.12,645,-41.28),(74,786,-66)),((20.68,645,-45.58),(36,790,-72)),((-0.94,645,-46.44),(4,792,-74))],bulge=.72)
    for a,b,w in(((44,744,63),(41,758,64),6),((62,752,57),(60,770,59),8),((82,762,44),(90,780,44),8),((100,768,20),(111,795,16),9),((106,772,-30),(114,792,-32),8),((82,776,-60),(84,800,-62),9),((52,780,-70),(50,803,-72),10),((18,784,-74),(14,820,-76),12)):tuft(fs,a,b,w)
    p=Part('tabard',bias=(1.4,.8,1));slab(p,[[(-44,645,70),(0,645,72),(41,645,70)],[(-42,700,68),(0,700,71),(40,700,68)],[(-39,770,65),(0,770,68),(39,770,65)],[(-37.5,835,62),(0,845,65),(37.5,835,62)],[(-19,856,61.5),(0,877,63),(19,856,61.5)]],3);P.append(p)
    p=Part('tab',bias=(1.4,.8,0));slab(p,[[(-26.5,650,73),(0,650,75.5),(26.5,650,73)],[(-26.5,752,71),(0,752,74),(26.5,752,71)],[(-13,770,71),(0,787.5,73),(13,770,71)]],2.5);P.append(p)
    p=Part('pouch',bias=(1.5,1,1));lathe(p,87,30,[(5,658),(7,668),(9,674),(15,690),(17,698),(12,709),(5,713)],7);P.append(p)
    # ------------------------------------------------------------ ARMS
    def aring(p,s,top,bot,xc,hd,sy,n=8,flat=2.2):
        c=(np.array(top,float)+bot)/2;h_=(np.array(top,float)-bot)/2;r=[]
        for i in range(n):
            a=2*pi*i/n;k_,m_=cos(a),sin(a);q=c+h_*(spow(k_,2/flat) if abs(k_)>1e-9 else 0);o=hd*(spow(m_,2/flat) if abs(m_)>1e-9 else 0);r.append(p.add(q[0]-CX,q[1],X(xc)+o,(xc+o,sy)))
        return r
    def arm(nm,s,secs,n=8,flat=2.2,part=None,caps=(1,1)):
        p=part or Part(nm,side=(.62*s,.78));r=[aring(p,s,*q,n=n,flat=flat) for q in secs]
        for a,b in zip(r,r[1:]):p.loft(a,b)
        for c,q in zip(caps,(r[0],r[-1])):
            if c:p.f.append(tuple(q))
        return p
    def fingers(p,s,U,L,tips,zs,bend=.5):
        """U,L = knuckle top/bottom, tips = per finger [(mid top, mid bottom),(end top, end bottom), side y]"""
        for (z0,z1,e0,e1),((mt,mb),(et,eb),sy) in zip(zs,tips):
            rs=[]
            for t_,T_,B_ in((0,U,L),(.5,mt,mb),(1,et,eb)):
                c0=z0+(e0-z0)*t_;c1=z1+(e1-z1)*t_;yy=664+(sy-664)*t_;rs.append([p.add(q[0]-CX,q[1],X(z),(z,yy)) for q,z in((T_,c0),(T_,c1),(B_,c1),(B_,c0))])
            p.loft(rs[0],rs[1]);p.loft(rs[1],rs[2]);p.f.append(tuple(rs[2]))
    P.append(arm('arm_R',-1,[((366,466),(400,510),985,33,470),((333,498),(384,528),986,36,500),((315,524),(357,549),984,33,528),((299,540),(332,566),980,30,552),((278,551),(314,584),978,30,570),((258,570),(296,600),981,27,588),((236,594),(266,617),988,22,608),((218,614),(241,632),997,18,626)],caps=(1,0)))
    p=arm('hand_R',-1,[((221,610),(243,630),997,18,623,),((203,631),(238,648),1004,20,640),((189,647),(217,656),1014,26,664)],n=6,flat=2.8)
    fingers(p,-1,(189,647),(214,657),[(((178,668),(193,672)),((178,697),(187,699)),697),(((177,669),(196,674)),((180,700),(191,697)),702),(((180,670),(199,672)),((186,699),(196,694)),706),(((183,668),(203,668)),((196,691),(203,684)),698)],[(990,1003,989,1001),(1003,1016,1000,1012),(1016,1029,1014,1026),(1029,1041,1030,1041)])
    q0=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((236,626,1012,636),(222,646,1016,640),(222,650,1034,646),(236,630,1032,642))];q1=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((240,650,1026,655),(221,655,1028,658),(221,655,1044,656),(240,650,1042,653))];q2=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((230,680,1042,674),(220,672,1042,676),(220,672,1052,676),(230,680,1052,674))]
    p.f.append(tuple(q0));p.loft(q0,q1);p.loft(q1,q2);p.f.append(tuple(q2));P.append(p)
    P.append(arm('arm_L',1,[((573,466),(539,510),985,33,470),((612,504),(562,531),986,37,500),((633,526),(584,556),984,34,528),((648,540),(608,577),980,32,552),((664,548),(622,592),978,31,570),((684,566),(642,605),981,28,588),((704,590),(672,617),988,23,608)],caps=(1,0)))
    p=arm('bracer_L',1,[((674,570),(656,613),984,30,592),((682,566),(660,614),984,31,592),((702,582),(676,624),990,27,606),((725,606),(698,636),998,22,624),((715,610),(702,628),999,16,624)],caps=(0,0));tuft(p,(681,570,X(984)),(679,549,X(984)),1) if 0 else None
    v=[p.add(x-CX,y,X(984)+d,(984+d,592)) for x,y,d in((678.5,549,0),(673,585,16),(694,574,14),(673,585,-16),(694,574,-14),(674,588,0),(733,611,0))];p.f+=[(v[0],v[1],v[2]),(v[0],v[4],v[3]),(v[0],v[3],v[1]),(v[0],v[2],v[4]),(v[2],v[1],v[6]),(v[4],v[6],v[3]),(v[2],v[6],v[4]),(v[1],v[3],v[6])];P.append(p)
    p=arm('hand_L',1,[((722,606),(696,630),997,19,623),((738,622),(702,650),1004,22,640),((753,646),(722,658),1014,27,664)],n=6,flat=2.8)
    fingers(p,1,(753,646),(727,659),[(((763,668),(747,672)),((757,705),(753,700)),697),(((764,670),(745,674)),((751,706.5),(747,700)),702),(((760,672),(741,676)),((744,700),(740,694)),706),(((757,668),(737,672)),((741,699),(738,692)),698)],[(990,1003,992,998),(1003,1016,1003,1009),(1016,1029,1017,1023),(1029,1041,1032,1038)])
    q0=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((702,630,1012,636),(718,648,1016,640),(718,652,1034,646),(702,634,1032,642))];q1=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((702,660,1026,655),(719,658,1028,658),(719,658,1044,656),(702,660,1042,653))];q2=[p.add(x-CX,y,X(z),(z,sy)) for x,y,z,sy in((708,674,1040,668),(717,670,1040,668),(717,670,1050,668),(708,674,1050,668))]
    p.f.append(tuple(q0));p.loft(q0,q1);p.loft(q1,q2);p.fan(p.add(717-CX,690,X(1046),(1046,680)),q2);P.append(p)
    # ------------------------------------------------------------ LEGS: human on his right, beast on his left
    An=around([0,36,72,108,144])
    def leg(nm,spec,p_=2.25,bias=(1,1,1)):
        l=Part(nm,bias=bias);r=[]
        for y,x0,x1,z0,z1,*e in spec:
            a,b=x0-CX,x1-CX;db,df=X(z0),X(z1);yb=e[0] if e else y;r.append([l.add((a+b)/2+(b-a)/2*x,yy,d) for x,yy,d in sect(An,1,db,df,(db+df)/2,p_,(yb,(y+yb)/2,y))])
        l.f.append(tuple(r[0]))
        for a,b in zip(r,r[1:]):l.loft(a,b)
        l.f.append(tuple(r[-1]));P.append(l);return l
    leg('leg_R',[(690,404,450,982,1044),(725,392,445,972,1050),(755,380,436,967,1050),(790,381.5,431,969,1044),(812,384,430.5,971,1042),(832,384.5,430,970,1043),(848,382.5,428,966,1036),(870,378.5,431,960,1030),(890,379,430,959,1024),(910,382,424,963,1017),(930,383.5,417.5,968,1009),(944,384,415,969,1006),(958,384,415.5,968,1008)])
    b=Part('foot_R');rs=[]
    for z,yt,ti,to,xi,xo,ys in((958,982,414,396,417,390,1003),(964,962,415,386,417.5,384,1002),(985,953,416,384,417.5,379,1002),(1004,956,415,384,416.5,374,1003),(1022,976,413,377,415.5,366,1005),(1038,992,410,369,413,359,1006),(1052,1000,406,363,410,355,1007),(1060,1007,400,362,405,356,1010)):
        rs.append([b.add(q[0]-CX,q[1],X(z)) for q in((xi,1020,z),(xi,ys,z),(ti,yt,z),(to,yt,z),(xo,ys,z),(xo,1020,z))])
    for a,c in zip(rs,rs[1:]):b.loft(a,c)
    b.f+=[tuple(rs[0]),tuple(rs[-1])];P.append(b)
    l=leg('leg_L',[(690,490,538,982,1044),(725,496,558,974,1054),(750,508,572,978,1064),(785,509,571,983,1059),(810,509.5,568,986,1057),(828,508.5,567,984,1055,824),(845,507,566,974,1050,836),(862,504.5,565,966,1043,850),(878,511,559,960,1022,866),(893,513,554,944,1006,884),(908,509.5,554.5,935,993,902),(924,511.5,552.5,939,990,922),(944,519,553,952,993,944),(962,522,558,959,1003,962),(976,519.5,565,962,1017,978),(988,520,571,964,1028,990),(1000,524,573,975,1032,1000)])
    for a,b,w in(((566,775,1000),(577,792,1002),7),((562,806,1000),(571,824,1002),6),((560,850,990),(567,868,990),6),((510,850,990),(503,868,990),6),((512,900,965),(507.5,920,965),6),((562,962,990),(572,975,994),6),((566,978,1000),(575,990,1002),6),((522,972,985),(517,982,985),5),((540,845,976),(540,853,962),6),((540,888,948),(540,895,935),6),((540,915,940),(540,926,941),5)):tuft(l,(a[0]-CX,a[1],X(a[2])),(b[0]-CX,b[1],X(b[2])),w)
    b=Part('hoof_L')
    for xa,xb,ex in((522,549.5,0),(551.5,580,1)):          # cloven: two toes
        rs=[]
        for z,yt,k_ in((979,998,.9),(1000,993,1),(1020,992,1),(1034,1002 if not ex else 999,.9),(1043,1017,.62)):
            hw=(xb-xa)/2*k_;m_=xa+hw if ex else xb-hw;tw=hw*.8;rs.append([b.add(q[0]-CX,q[1],X(z)) for q in((m_-hw,1020),(m_-tw-(0 if ex else 1),yt),(m_+tw+(0 if not ex else -3),yt),(m_+hw,1020))])
        for a,c in zip(rs,rs[1:]):b.loft(a,c)
        b.f+=[tuple(rs[0]),tuple(rs[-1])]
    P.append(b)
    return P
def coords(p,n):
    v=np.array(p.v);q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.array(p.sc,float)
    if n=='back' and p.name[:5]=='stole' and not REAL:q=np.c_[v[:,0]+CX,v[:,1]];n='front'      # back of the stoles: the front drawing, greyed (the two drawings disagree by 10-17px)
    return (q-VO[n])*K
REAL=False      # check.py: measure the stoles where they really are
def inview(p,n):
    nm=p.name
    if n=='side':return not(nm in('leg_R','foot_R','pouch','furpad','halo') or nm[:5] in('stole','chamr') or nm in('arm_L','hand_L','bracer_L','capelet_L','brooch_L','charm_L'))
    if n=='sideL':return nm in('antler_L','skull','mane','capelet_L','furpad','arm_L','belt','buckle','leg_L','hoof_L','brooch_L','tabard','tab','halo','charm_L')
    return REAL or not(n=='back' and nm[:5]=='stole')
def _old(p,n):return not(n=='side' and (p.name in('pouch_big','pouch_small','panel') or p.name[:5]=='under' or p.name.endswith('_L')))
def sil(P,n):
    r=np.zeros(MASK[n].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f:cv2.fillPoly(r,[np.round(q[list(f)]*16).astype(np.int32)],1,shift=4)
    return r>0
def cont(m):
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5);return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=5,lim=8):
    """pull silhouette vertices onto the painted outline"""
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in DRAWN:
            tgt=cont(MASK[n]);tt=cKDTree(tgt);src=cKDTree(cont(sil(P,n)))
            for p in P:
                if not inview(p,n) or p.name[:4] in('broo','buck','tab','halo','char','antl','face'):continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2 or (p.name=='leg_L' and p.v[i][1]<778) or (p.name=='leg_R' and p.v[i][1]<770) or (p.name=='mane' and n=='sideL'):continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<lim:mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            arm=p.name[:3] in('arm','han','bra')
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
    return snap(build0())
def build_tiny():
    """the sheet's own spec: about 280 triangles, one flat colour per triangle"""
    P=[]
    def ring(p,n,w,db,df,ys,rot=0,cx=0,dw=None):return [p.add(cx+x,y,d) for x,y,d in sect([2*pi*(i+rot)/n for i in range(n)],w,db,df,(db+df)/2 if dw is None else dw,2,ys)]
    h=Part('halo',kind='shell',bias=(1,1,1));A=[2*pi*i/8 for i in range(8)];a=[h.add(64*sin(t),301-66*cos(t),-95) for t in A];b=[h.add(52*sin(t),301-54*cos(t),-95) for t in A];h.loft(a,b)
    for q in((0,191),(-66,229),(66,229),(-97,299),(97,299),(0,407)):
        u=np.array((q[0],q[1]-301.));u/=np.linalg.norm(u);v=np.array((-u[1],u[0]));c=np.array((0,301.))+u*71;h.f.append(tuple(h.add(*z,-95) for z in(q,c+v*8,c-v*8)))
    P.append(h)
    for s,nm in((1,'antler_L'),(-1,'antler_R')):
        p=Part(nm);tube(p,[(s*x,y,X(d),r) for x,y,d,r in((32,338,1025,11),(122,292,967,9),(73,229,1012,0))],3,False);tube(p,[(s*x,y,X(d),r) for x,y,d,r in((112,296,958,10),(85,191,945,0))],3,False);tube(p,[(s*x,y,X(d),r) for x,y,d,r in((117,288,950,8),(126,215,896,0))],3,False);tube(p,[(s*x,y,X(d),r) for x,y,d,r in((46,324,1019,8),(31,273,1055,0))],3,False);P.append(p)
        c=Part('charm'+nm[-2:]);lathe(c,s*102.5,X(964),[(0,310),(11,366)],3);P.append(c)
    f=Part('face');v=[f.add(*q) for q in((-30,350,34),(0,350,50),(0,432,50),(-14,430,44),(-30,404,34),(-32,350,0),(-30,410,0))];f.f+=[(v[0],v[1],v[2],v[3],v[4]),(v[5],v[0],v[4],v[6]),(v[6],v[4],v[3])];P.append(f)
    c=Part('skull');a=[c.add(*q) for q in((-34,350,46),(0,334,28),(34,350,46),(37,368,0),(32,380,-22),(-32,380,-22),(-36,368,0))];t=c.add(0,331,0)
    c.fan(t,a);b=[c.add(*q) for q in((-34,354,50),(0,362,58))];m=[c.add(*q) for q in((38,384,48),(8,410,100),(28,414,70),(3,454,113))];c.f+=[(a[0],a[1],b[1],b[0]),(a[1],a[2],b[1]),(a[2],m[0],b[1]),(a[2],a[3],m[0]),(b[1],m[0],m[2],m[1]),(m[1],m[2],m[3])];P.append(c)
    m=Part('mane');r=[ring(m,6,36,-44,-6,(362,364,366),.5),ring(m,6,76,-94,26,(424,424,426),.5),ring(m,6,58,-108,70,(478,468,470),.5)];m.loft(r[0],r[1]);m.loft(r[1],r[2]);m.fan(m.add(0,524,-6),r[2]);P.append(m)
    t=Part('torso');r=[ring(t,6,90,-74,56,(474,474,484),.5),ring(t,6,80,-58,72,(602,602,604),.5)];a,b=r;t.paint=[]      # painted by hand: skin, sash, fur
    SK,FU,SA=((120,160,216),(104,142,200)),((72,88,110),(58,72,92)),((86,166,214),(70,144,194));V_=lambda i:np.array(t.v[i])
    e=min(range(6),key=lambda i:-(V_(a[i])[2]+V_(a[(i+1)%6])[2]));e2=(e+1)%6;L,R=(e,e2) if V_(a[e])[0]<0 else (e2,e)
    mix=lambda i,j,u:t.add(*(V_(i)*(1-u)+V_(j)*u));p1,p2,q1,q2=mix(a[L],a[R],.62),mix(a[L],a[R],.8),mix(a[L],b[L],.86),mix(b[L],b[R],.2)
    for f_,c_ in(((a[L],p1,q1),SK[0]),((p1,p2,q2),SA[0]),((p1,q2,b[L]),SA[0]),((p1,b[L],q1),SA[0]),((p2,a[R],b[R]),FU[0]),((p2,b[R],q2),FU[1])):t.f.append(f_);t.paint.append(c_)
    for i in range(6):
        if i==e:continue
        j=(i+1)%6;t.f.append((a[i],a[j],b[j],b[i]));s_=(V_(a[i])+V_(a[j]))[0];t.paint+=list(FU if s_>1 else SK if s_<-1 else (FU[0],(196,208,216)))
    P.append(t)
    b=Part('belt');r=[ring(b,6,86,-60,76,(600,600,602),.5),ring(b,6,88,-60,78,(648,648,654),.5)];b.loft(*r);b.paint=[c_ for i in range(6) for c_ in((70,140,188),(58,122,166))];P.append(b)
    k=Part('buckle',kind='front');k.f.append(tuple(k.add(*q) for q in((0,600,80),(28,632,79),(0,664,80),(-28,632,79))));P.append(k)
    for s,nm in((1,'capelet_L'),(-1,'capelet_R')):
        c=Part(nm,kind='cap');v=[c.add(s*x,y,d) for x,y,d in((40,470,52),(57,484,46),(66,428,-24),(131,446,-27),(44,470,-88),(70,498,-84))];c.f+=[(v[0],v[1],v[3],v[2]),(v[2],v[3],v[5],v[4])];P.append(c)
    for s,nm,q in((1,'furpad',(152,500)),(-1,'pauldron',(150,491))):
        c=Part(nm,kind='cap');v=[c.add(s*x,y,d) for x,y,d in((104,452,-26),(80,488,34),(q[0],q[1],-28),(80,494,-82))];c.f+=[(v[0],v[1],v[2]),(v[0],v[2],v[3])];P.append(c)
    for s,nm in((1,'stole_L'),(-1,'stole_R')):
        c=Part(nm,kind='shell');r=[[c.add((x-CX)*-s,y,d) for x in(a,b)] for y,a,b,d in((484,386,410,50),(600,361,386,50),(700,285,321,10))];c.loft(r[0],r[1],False);c.loft(r[1],r[2],False);c.f.append((r[2][0],r[2][1],c.add((299-CX)*-s,786,0)));P.append(c)
    c=Part('skirt',kind='shell');T=[(-10,645,68),(-60,645,46),(-76,645,0),(-56,645,-48),(2,645,-58)];B=[(-14,712,68),(-74,757,52),(-110,792,0),(-84,830,-58),(2,897,-74)];c.loft([c.add(*q) for q in T],[c.add(*q) for q in B],False);P.append(c)
    c=Part('furskirt',kind='shell');T=[(-x,y,d) for x,y,d in T];T[-1]=(2,645,-58);T[0]=(10,645,68);B=[(30,748,66),(76,772,52),(112,795,0),(84,800,-58),(2,815,-74)];c.loft([c.add(*q) for q in T],[c.add(*q) for q in B],False);P.append(c)
    c=Part('tabard',kind='shell');c.f.append(tuple(c.add(*q) for q in((-42,645,72),(41,645,72),(37.5,835,66),(0,877,66),(-37.5,835,66))));P.append(c)
    c=Part('tab',kind='front');c.f.append(tuple(c.add(*q) for q in((-26,650,77),(26,650,77),(26,752,74),(0,787,73),(-26,752,74))));P.append(c)
    def limb(p,secs,tip=None):
        r=[[p.add(q[0]-CX,q[1],X(q[2]),(q[2],q[1])) for q in s] for s in secs]
        for a,b in zip(r,r[1:]):p.loft(a,b)
        if tip:p.fan(p.add(tip[0]-CX,tip[1],X(tip[2]),(tip[2],tip[1])),r[-1])
        P.append(p)
    S=lambda t,b,z,h_:[(t[0],t[1],z),(b[0],b[1],z-h_),(b[0],b[1],z+h_)]
    limb(Part('arm_R',side=(-.62,.78)),[S((345,470),(384,528),986,40),S((280,549),(314,586),979,34),S((218,614),(241,634),997,20)])
    limb(Part('hand_R',side=(-.62,.78)),[S((224,608),(243,636),999,20),S((186,650),(216,660),1016,26)],(182,700,1016))
    limb(Part('arm_L',side=(.62,.78)),[S((594,470),(562,531),986,40),S((682,562),(646,606),984,32)])
    limb(Part('bracer_L',side=(.62,.78)),[S((680,550),(656,614),984,34),S((730,610),(698,637),998,24)])
    limb(Part('hand_L',side=(.62,.78)),[S((720,602),(698,634),999,20),S((754,646),(720,660),1016,26)],(754,706,1016))
    Q=lambda y,a,b,z0,z1,yb=None:[(a,yb or y,z0),(b,yb or y,z0),(b,y,z1),(a,y,z1)]
    limb(Part('leg_R'),[Q(730,400,436,985,1040),Q(860,379,431,962,1036),Q(960,384,415.5,968,1008)])
    limb(Part('foot_R'),[Q(957,384,417,962,1010),Q(1020,372,417,956,1024)],(372,1018,1062))
    limb(Part('leg_L'),[Q(730,500,560,985,1045),Q(850,505,567,966,1054,842),Q(912,509,555,934,994),Q(996,519,574,966,1030)])
    limb(Part('hoof_L'),[Q(996,524,574,976,1028),Q(1020,522,580,978,1040)])
    return P
