"""Faceless void assassin - hand-measured geometry. Units are sheet pixels (1344px-wide sheet).
x: + = his left | y: sheet Y (down, ground = 686) | d: depth, + = forward (side-view X - 692)"""
import os,cv2,numpy as np
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=3.;CX=373.;BX=1082.;SX=692.;GY=687.;VO={'front':(155,142),'side':(590,142),'back':(865,142)}
ART={n:cv2.imread(S+n+'.png',-1) for n in VO};MASK={n:a[...,3]>0 for n,a in ART.items()}
class Part:
    """views: how strongly each drawing colours the part. kind: closed solid, or sheet (two-sided cloth, faces oriented away from `away`)"""
    def __init__(s,name,front=1,side=1,back=1,kind='closed',away=None,lim=7):
        s.name=name;s.v=[];s.f=[];s.views=dict(front=front,side=side,back=back);s.kind=kind;s.away=away;s.lim=lim
    def add(s,x,y,d):s.v.append((float(x),float(y),float(d)));return len(s.v)-1
    def loft(s,A,B,closed=True):
        n=len(A)
        for i in range(n if closed else n-1):
            j=(i+1)%n;q=(A[i],A[j],B[j],B[i]);q=tuple(k for a,k in enumerate(q) if k!=q[a-1])
            if len(q)>2:s.f.append(q)
    def lofts(s,R,closed=True):
        for a,b in zip(R,R[1:]):s.loft(a,b,closed)
    def fan(s,c,R):
        for i in range(len(R)):s.f.append((c,R[i],R[(i+1)%len(R)]))
    def mirror(s,name):
        v=s.views;m=Part(name,v['front'],v['side'],v['back'],s.kind,s.away and (-s.away[0],*s.away[1:]),s.lim);m.v=[(-x,y,d) for x,y,d in s.v];m.f=[tuple(reversed(f)) for f in s.f];return m
base=lambda p:(p.name if isinstance(p,Part) else p).split('_')[0]
def spow(v,p):return np.sign(v)*abs(v)**p if abs(v)>1e-9 else 0.
def sect(angs,w,db,df,dw,p,ys,cx=0):
    """super-elliptic cross-section, angle 0 = front; ys=(back,side,front) heights"""
    o=[]
    for a in angs:
        k=spow(cos(a),2/p);o.append((cx+w*spow(sin(a),2/p),ys[1]+(ys[2]-ys[1])*max(k,0)**1.5+(ys[0]-ys[1])*max(-k,0)**1.5,dw+(df-dw)*k if k>=0 else dw+(dw-db)*k))
    return o
def around(half):return [deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
def build0():
    P=[]
    # ------------------------------------------------------------ HOOD: arches from the opening back to the spine, over a black void
    h=Part('hood',1.6,1.25,1.3)
    AR=[[(31,223.5,20),(28.5,212,24),(23.5,199,31),(18,186,39),(10,181.5,50),(0,186,58)],
        [(34,224.5,15),(33.5,213,17),(28.5,196,25),(22.5,179,33),(12.5,169.5,45),(0,173.5,52)],
        [(36.5,226,10),(38,214,9),(33,193,19),(26.5,173,28),(14,161.5,38),(0,165,43.5)],
        [(36,228,-4),(41,217,-6),(37,197,-3),(32,172,2),(20,156.5,8),(0,148.5,9)],
        [(29,228,-21),(35,217,-23),(33,196,-17),(27,172,-16),(17,158.5,-14),(0,156.5,-16)]]
    spine=[h.add(*q) for q in((0,229,-31),(0,214,-33),(0,197,-25),(0,179,-23.5),(0,165,-21))];rows=[]
    for A in AR:
        l=[h.add(*q) for q in A];r=[h.add(-x,y,d) for x,y,d in A[:-1]];rows.append(l+r[::-1])
    h.lofts(rows,False);sp=spine+[rows[-1][5]];L=rows[-1]
    h.loft(L[:6],sp,False);h.loft(L[5:],sp[::-1],False)
    lip=[h.add(x*.86,y+(2 if abs(x)<20 else 0),d-9) for x,y,d in [h.v[i] for i in rows[0]]];h.loft(lip,rows[0],False);P.append(h)
    v=Part('void',1,0,0);g=[]                                    # nothing in there
    for y,w,dc,de in((181,13,42,30),(190,20,45,28),(203,26,47,20),(217,31,46,17),(230,33,40,13),(241,34,35,9),(254,34,28,0)):g.append([v.add(x*w,y+0,de+(dc-de)*(1-abs(x)**1.8)) for x in(-1,-.62,0,.62,1)])
    v.lofts(g,False);bk=[v.add(0,y,-4) for y in(181,203,254)]
    v.f+=[tuple(g[0])+(bk[0],),tuple(g[-1][::-1])+(bk[2],)]
    for e in(0,4):v.f.append(tuple(q[e] for q in g)+(bk[2],bk[0]))
    P.append(v)
    # ------------------------------------------------------------ COWL
    s=Part('cowl',1.5,1,1.3);A=around([0,20,42,68,94,122,152]);r=[]
    for yb,ys,yf,w,db,df,dw in((224,222,238,32,-30,32,0),(229,226,245,42,-40,39,-2),(238,233,252,50,-46,45,-4),(248,240,261,58,-49,47.5,-5),(260,247,270,63,-51,47,-6),(268,251,276.5,61,-45,45,-6),(266,251,272,52,-38,38,-4)):r.append([s.add(*q) for q in sect(A,w,db,df,dw,2.05,(yb,ys,yf))])
    s.lofts(r);P.append(s)
    # ------------------------------------------------------------ TORSO
    t=Part('torso',1.15,1,1.05);A=around([0,20,42,66,90,116,146])
    r=[[t.add(*q) for q in sect(A,*a)] for a in((46,-34,28,-4,2,(246,246,252)),(64,-40,40,-4,2.3,(262,262,268)),(64,-41,46,-2,2.4,(286,286,288)),(62,-38,49.5,2,2.4,(310,310,310)),(56.5,-33,50,6,2.4,(333,333,333)),(54,-28,49,10,2.4,(350,350,350)),(54,-26,50,11,2.4,(374,374,374)),(54,-25,50,11,2.4,(399,399,399)))]
    t.lofts(r);t.fan(t.add(0,243,0),r[0]);t.f.append(tuple(r[-1]));P.append(t)
    # ------------------------------------------------------------ SASH AND BELTS
    A16=around([0,22,44,68,90,114,138,160])
    def band(name,rows,**k):
        b=Part(name,1.3,1,1.1);r=[[b.add(*q) for q in sect(A16,*a)] for a in rows];b.lofts(r);P.append(b);return b
    band('sash',[(54,-27,50.5,11,2.4,(350,350,352)),(54.5,-29,53,11,2.4,(351,351,353)),(54.5,-29,54,11,2.4,(364,364,364)),(54.5,-29.5,55,11,2.4,(379,379,380)),(56.5,-29,56,11,2.4,(392,392,397)),(54,-26,51,11,2.4,(397,397,405))])
    band('belt',[(55,-28,52.5,11,2.4,(362.5,362.5,363)),(56.5,-31,56.5,11,2.4,(362.5,362.5,363)),(56.5,-31,56.5,11,2.4,(377,377,379)),(55,-28,52.5,11,2.4,(377,377,379))])
    b=Part('sling',1.3,1,1.1);r=[]                                  # loose belt, low on both hips
    lo=lambda x,d:398+31*min(1,(abs(x)/58)**1.6)-(4 if d<0 else 0)
    for o,y in((1,-6),(3.6,-6),(3.6,6),(1,6)):r.append([b.add(x,lo(x,d)+y,d) for x,_,d in sect(A16,62+o,-35-o,55+o,9,2.3,(0,0,0))])
    b.lofts(r);P.append(b)
    b=Part('buckle',2,0,0);o=(-5.5,377.5,58);r=[[b.add(o[0]+q*cos(a),o[1]+q*.9*sin(a),e) for a in np.arange(8)*pi/4] for q,e in((9,56),(9.5,59.5),(7.5,60.5))];b.lofts(r);b.f.append(tuple(r[-1]));P.append(b)
    # ------------------------------------------------------------ COAT SKIRT: one sheet per half, split at the front and at the back
    c=Part('coat_L',1.15,1,1.1,'sheet',(0,430,8),9)
    #   top            middle           hem
    C=[((4,397,52),(14,452,58),(28,535,62)),((20,397,52),(30,452,58),(45,524.5,60)),((36,397,48),(48,452,53),(60,513,46)),((44,397,42),(58,452,42),(65,493,33)),((49,397,34),(64,452,33),(70,500.5,28)),
       ((54,397,22),(71,452,20),(83,490,16)),((55,397,8),(73,452,2),(82,487,0)),((53,397,-6),(70,452,-15),(74,494,-23)),((47,397,-17),(60,452,-28),(66,501,-33)),((36,397,-24),(46,452,-37),(55,506,-41)),((26,397,-27),(33,452,-41),(40.5,521,-48)),((24,397,-27.5),(29,452,-41.5),(35,504,-46)),((12,397,-28),(15,452,-43),(23,528,-53)),((0,397,-28),(0,449,-43),(9.5,537,-55))]
    g=[[c.add(*q[k]) for q in C] for k in range(3)];c.lofts(g,False);P+=[c,c.mirror('coat_R')]
    k=Part('tail',1.6,.5,0)                                       # purple sash end
    f=[[k.add(*q) for q in w] for w in(((-40,394,52),(-22,394,55)),((-50,425,56),(-24,425,58)),((-54,466,58.5),(-25,463,61)),((-46,481,60),(-26.5,491.5,62)))];g=[[k.add(x*.99,y,d-3) for x,y,d in [k.v[i] for i in w]] for w in f]
    r=[w+z[::-1] for w,z in zip(f,g)];k.lofts(r);k.f+=[tuple(r[0]),tuple(r[-1])];P.append(k)
    # ------------------------------------------------------------ CURVED BLADES worn on the body: flat tubes along a path
    def blade(name,path,V,lim=6):
        """path: (x,y,d, half width, half thickness); the width lies in the picture plane, across the path"""
        b=Part(name,*V,lim=lim);Q=np.array(path,float);r=[]
        for i,q in enumerate(Q):
            t_=Q[min(i+1,len(Q)-1),:2]-Q[max(i-1,0),:2];t_/=np.hypot(*t_);n=np.array((-t_[1],t_[0]));s_=Q[min(i+1,len(Q)-1),:3]-Q[max(i-1,0),:3];s_/=np.linalg.norm(s_);w=np.array((*n,0.));z=np.cross(s_,w);z/=np.linalg.norm(z)
            r.append([b.add(*(q[:3]+w*q[3]*a+z*q[4]*e)) for a,e in((1,0),(.45,1),(-.45,1),(-1,0),(-.45,-1),(.45,-1))])
        b.lofts(r);b.f+=[tuple(r[0]),tuple(r[-1])];P.append(b);return b
    blade('jambiya',[(-14,354,58,3,2.5),(-20,352.5,59,6,3.8),(-26,360,57,5,3.5),(-31,378,57,3.2,3),(-34,383,56,7.5,4.5),(-38,392,55.5,10.5,5),(-47,411,54,8.7,5),(-50,416,53,7,3.5),(-62,434,42,6.5,3),(-79,446,18,4.6,2.4),(-97,449.5,-14,1,1)],(1.6,0,0))
    blade('scabbard',[(54,357,-36,4,4),(49,355,-36,6,5.5),(42,358,-36,5,5),(33,365,-37,4.2,4.5),(22,374,-38.5,5,5),(11,382,-40,7.8,5.5),(-4,392,-42,8,5.5),(-34,415.5,-47,8.3,5.5),(-64,433.5,-53,8.2,5),(-90,446.5,-60,6.8,6),(-107,449.5,-64,1.8,3)],(0,0,1.6))
    g_=Part('guard',0,0,1.6);f=[[g_.add(x,y,d) for x,y,d in((8.5,363,z),(13,361,z),(22,371,z-1),(27,378,z-1),(34.5,388,z),(30,390,z),(19,380,z-1),(13.5,374,z-1))] for z in(-42,-47)];g_.lofts(f);g_.f+=[tuple(f[0]),tuple(f[1])];P.append(g_)
    # ------------------------------------------------------------ POUCHES AND FLASKS
    def box(name,F,d0,d1,V,ch=.86):
        b=Part(name,*V,lim=4);m=np.mean(F,0);r=[[b.add(*(m+(np.array(q)-m)*k_),z) for q in F] for k_,z in((.9,d0),(1,d0+(d1-d0)*.2),(1,d0+(d1-d0)*.75),(ch,d1))];b.lofts(r);b.f+=[tuple(r[0]),tuple(r[-1])];P.append(b);return b
    box('pouch',[(-72,379.5),(-60,380),(-54,388),(-55,419),(-70,419),(-78,412),(-77.5,401)],-14,28,(1.4,.3,1.4),.85)
    box('case',[(61,424),(71,423.5),(73,427),(73,438),(62,440)],14,36,(1.4,.3,0),.9)
    def lathe(name,cx,d,pr):
        b=Part(name,1.5,0,0,lim=4);r=[[b.add(cx+q*sin(a),y,d+q*cos(a)) for a in np.arange(6)*pi/3+pi/6] for q,y in pr];b.lofts(r);b.f+=[tuple(r[0]),tuple(r[-1])];P.append(b)
    lathe('flask_1',38.5,56,[(3.5,386),(4,408),(3.6,414),(9.8,428),(8.5,439),(3,443.5)]);lathe('flask_2',58.5,43,[(3,409.5),(3.6,420),(3.4,421),(9,434),(8,444),(3,448.5)])
    def dagger(name,a,b_):
        a=np.array(a,float);b_=np.array(b_,float);u=b_-a;L=np.hypot(*u);u/=L;n=np.array((-u[1],u[0]));b=Part(name,2,0,0,lim=3);r=[]
        for t_,w in((-3.5,2.6),(0,3.9),(3.5,2.6),(5,1.5),(L*.4,1.8),(L*.45,3.2),(L*.8,2.6),(L,.3)):q=a+u*t_;r.append([b.add(*(q+n*w*e),z) for e,z in((1,56),(.0,60),(-1,56))])
        b.lofts(r);b.f+=[tuple(r[0]),tuple(r[-1])];P.append(b)
    dagger('dagger_1',(32.5,296),(8.5,339));dagger('dagger_2',(44,308),(24,349))
    # ------------------------------------------------------------ ARMS: rings across the limb, given by their upper and lower outline
    def ring(p,top,bot,dc,hd,n=8,flat=2.2):
        c=(np.array(top,float)+bot)/2;h_=(np.array(top,float)-bot)/2;o=[]
        for i in range(n):a=2*pi*i/n;q=c+h_*spow(cos(a),2/flat);o.append(p.add(q[0],q[1],dc+hd*spow(sin(a),2/flat)))
        return o
    AV=dict(front=1.2,side=0,back=1.2)
    a=Part('arm_L',**AV);r=[ring(a,*q) for q in(((88,279),(68,312),-7,23),((106,298),(84,323),-6,22),((123,313),(101,343),-5,22),((133,321),(112,354),-4,21),((139,328),(119,363),-4,19),((143,335),(125,360),-3,16))];a.lofts(r);a.f+=[tuple(r[0]),tuple(r[-1])];P+=[a,a.mirror('arm_R')]
    s=Part('sleeve_L',**AV);r=[ring(s,*q,n=10) for q in(((52,245),(56,300),-6,30),((70,251),(61,312),-6,32),((81,258),(64,316),-6,31),((93,272),(68,319),-6,29.5),((103,284),(74,321),-6,27.5))]
    hem=[(0,0),(0,-3),(-6,-7),(3,3),(-5,-5),(2,2),(-5,-5),(3,3),(-6,-7),(0,-3)];r.append([s.add(s.v[i][0]+6+x,s.v[i][1]+5+y*.6,s.v[i][2]) for i,(x,y) in zip(r[-1],hem)]);s.lofts(r);s.f.append(tuple(r[0]));R=s.mirror('sleeve_R')
    r.append([s.add(*(np.array(s.v[i])*.9+np.array((88,301,-6))*.1)) for i in r[-1]]);s.loft(r[-2],r[-1]);R=s.mirror('sleeve_R');P+=[s,R]
    b=Part('bracer_L',**AV);r=[ring(b,*q) for q in(((137,328),(114,358),-3,20),((150,343),(132,371),-3,18.5),((169,365),(150,385),-2,16.5),((184,383),(160,394),-1,14),((178,384),(164,391),-1,10))];b.lofts(r);P+=[b,b.mirror('bracer_R')]
    p=Part('plate_L',**AV);r=[]                                     # metal shell over the back of the forearm, and its wrist flap
    for (ex,ey),(tx,ty),dc,hd in(((132,342),(139,317.5),-3,21.5),((147,357),(157,342),-3,20),((166,379),(187,377),-2,18),((168,381),(189,381),-2,17),((185,384.5),(197,394.5),-1,13)):r.append([p.add(ex,ey,dc+hd),p.add((ex*.45+tx*.55),(ey*.45+ty*.55),dc+hd*.95),p.add(tx,ty,dc+hd*.35),p.add(tx,ty,dc-hd*.35),p.add((ex*.45+tx*.55),(ey*.45+ty*.55),dc-hd*.95),p.add(ex,ey,dc-hd)])
    p.lofts(r,False);p.kind='sheet';p.away=(140,372,-2);P+=[p,p.mirror('plate_R')]
    f=Part('hand_L',1,0,1,lim=5);r=[ring(f,(184,383),(163,393),-1,11,6,2.6),ring(f,(191,390),(168,399),0,15,6,2.8),ring(f,(200,402),(180,410),1,17.5,6,3)];f.lofts(r);f.f+=[tuple(r[0]),tuple(r[-1])]
    def finger(z,L,w=3.9):
        rs=[]
        for t_,T,B,k_ in((0,(199.5,401),(183,411),1),(.5,(206,414),(194,419),.92),(1,(210.5,431),(203,433),.72)):
            T=np.array((199.5,401.))+(np.array(T,float)-(199.5,401))*L;B=np.array((183,411.))+(np.array(B,float)-(183,411))*L;m=(T+B)/2;hw=(T-B)/2;rs.append([f.add(*(m+hw*e),z+w*k_*q) for e,q in((1,-1),(1,1),(-1,1),(-1,-1))])
        f.lofts(rs);f.f+=[tuple(rs[0]),tuple(rs[-1])]
    for z,L in((-12.5,.86),(-3.8,.97),(4.8,1),(13.3,.93)):finger(z,L)
    th=[[f.add(*q) for q in w] for w in(((170,392,10),(178,397,17),(184,404,16),(172,399,8)),((172,402,20),(179,404,25),(183,410,23),(174,408,17)),((174,416,28),(178.5,416,31),(180,420,29),(176,420.5,26)))];f.lofts(th);f.f+=[tuple(th[0]),tuple(th[-1])];P+=[f,f.mirror('hand_R')]
    b=Part('hidden',1.5,0,0,lim=5);Q=[(126,357,20,3),(133,360,22,7.5),(143,373,23,8),(155,390,22,7.5),(162,396,20,7),(166,402,20,4.2),(190,430,20,4.4),(207,449,20,3),(215,460.5,20,.4)];r=[]      # left wrist blade
    for i,(x,y,d,w) in enumerate(Q):
        t_=np.subtract(Q[min(i+1,8)][:2],Q[max(i-1,0)][:2]).astype(float);t_/=np.hypot(*t_);n=np.array((t_[1],-t_[0]));r.append([b.add(x+n[0]*w*e,y+n[1]*w*e,d+z) for e,z in((1,0),(0,3.2),(-1,0),(0,-2))])
    b.lofts(r);b.f+=[tuple(r[0]),tuple(r[-1])];P.append(b)
    # ------------------------------------------------------------ SHOULDERS: leather on the right, lamellar steel on the left
    def saddle(name,G,c,**k):
        """rows from the front edge over the top to the back edge, with a thickness towards c"""
        p=Part(name,**k);c=np.array(c,float);r=[[p.add(*q) for q in w] for w in G];n=[[p.add(*(np.array(q)+(c-q)/np.linalg.norm(c-q)*3)) for q in w] for w in G]
        p.lofts(r,False);p.lofts(n,False);a=[w[0] for w in r]+r[-1][1:]+[w[-1] for w in r[::-1]][1:]+r[0][::-1][1:-1];b=[w[0] for w in n]+n[-1][1:]+[w[-1] for w in n[::-1]][1:]+n[0][::-1][1:-1];p.loft(a,b);P.append(p)
    SV=dict(front=1.3,side=.35,back=1.3)
    def plates(top,bot,Z):
        """top: silhouette points inner->outer, bot: lower edge as drawn in the front and back views"""
        t_=np.array(top,float);b_=np.array(bot,float);G=[]
        for z,k_ in((Z,0),(Z*.82,.5),(Z*.36,.93),(0,1),(-Z*.36,.93),(-Z*.82,.5),(-Z,0)):q=b_+(t_-b_)*k_;G.append([(x,y,z-6) for x,y in q])
        return G
    saddle('pad',plates([(-44,239),(-62,242.5),(-82.5,247.5)],[(-47,265),(-58,269),(-71,263)],33),(-58,285,-6),**SV)
    saddle('lame_3',plates([(92,272),(112,284),(117.5,296.5)],[(83,285),(92,294),(103,299)],31),(80,310,-6),**SV)
    saddle('lame_2',plates([(88,260),(105,272),(111.5,284)],[(80,272),(87,283),(99,287)],33),(74,300,-6),**SV)
    saddle('lame_1',plates([(80,246),(99,258),(106.5,271)],[(72,261),(80,272),(97,273.5)],35),(68,290,-6),**SV)
    saddle('spaulder',plates([(51.5,226),(70,233),(89.5,242.5)],[(42,255),(66,265),(82,252)],38),(60,285,-6),**SV)
    # ------------------------------------------------------------ TORN HALF CAPE, left shoulder
    c=Part('cape',.7,.9,1.5,'sheet',(40,330,60),9);rows=[]
    for x0,x1,y,d0,d1 in((36,74,256,-35,-36),(37,79,285,-42,-52),(38,83,322,-38,-64),(39,96,356,-30,-76),(39,112,382,-32,-88)):rows.append([c.add(x0+(x1-x0)*i/8,y,d0+(d1-d0)*i/8-2.5*(i%2)) for i in range(9)])
    rows.append([c.add(*q) for q in((39,391,-36),(53,385,-45),(62,402,-50),(84,411,-62),(86,398,-66),(98,424,-76),(104,409,-82),(109,447,-80),(121.5,420,-92))]);c.lofts(rows,False);P.append(c)
    # ------------------------------------------------------------ LEGS, WRAPS, SHOES
    p=Part('pelvis',0,0,0);r=[[p.add(*q) for q in sect(around([0,45,90,135]),*a)] for a in((50,-23,46,11,2.3,(396,396,396)),(56,-28,42,8,2.3,(450,450,450)),(44,-26,34,4,2.1,(492,492,492)),(14,-14,18,2,2,(508,508,508)))];p.lofts(r);p.f.append(tuple(r[-1]));P.append(p)
    def tube(name,spec,nn=(0,36,72,108,144),p_=2.25):
        l=Part(name);r=[]
        for y,xi,xo,x0,x1,*yf in spec:r.append([l.add(*q) for q in sect(around(nn),(xo-xi)/2,x0-SX,x1-SX,(x0+x1)/2-SX,p_,(y,y,yf[0] if yf else y),(xi+xo)/2)])
        l.lofts(r);l.f+=[tuple(r[0]),tuple(r[-1])];return l
    l=tube('leg_L',[(440,3,66,665,732),(480,3,73,662,735),(510,7,78,662.5,733.5),(545,12,84,654,733),(565,13,78,660,722.5),(576,20,70,664.5,715),(577,26,66,670,708)]);P+=[l,l.mirror('leg_R')]
    l=tube('wrap_L',[(574,27,70,667,711),(593,27,70.5,663.5,710.5),(612,33,68,667.5,706),(635,39.5,66.5,669,704),(649,39.5,69,668,706,648),(656,40,72,667,709,650),(655,45,67,672,703,651)],(0,45,90,135));P+=[l,l.mirror('wrap_R')]
    b=Part('boot_L',.75,1.5,1);rs=[]
    for z,yt,ti,to,xi,xo,ys,yb in((667.5,654,46,66,42,71,675,687),(682,648,45,68,40,72,674,687),(703,648,46,70,40.5,80,674,687),(718,658,50,76,43,86,675,687),(733,666,55,81,48,88.5,677,687),(746,668,62,83,56,87,677,683),(751.5,667.5,67,79,64,82,671,676)):rs.append([b.add(*q) for q in((xi,yb,z-SX),(xi,ys,z-SX),(ti,yt,z-SX),(to,yt,z-SX),(xo,ys,z-SX),(xo,yb,z-SX))])
    b.lofts(rs);b.f+=[tuple(rs[0]),tuple(rs[-1])];P+=[b,b.mirror('boot_R')]
    return P
def straps(P):
    """the crossed chest belts, laid onto the finished torso"""
    import trimesh
    t=next(p for p in P if p.name=='torso');m=trimesh.Trimesh(np.array(t.v),[q for f in t.f for q in tris(f)],process=False)
    for nm,C in(('strap_1',[(-56,262,1),(-38,275,1),(-17,294,1),(4,312,1),(28,327,1),(50,335,1),(62,336,0),(55,328,-1),(34,321,-1),(10,304,-1),(-8,290,-1),(-32,271,-1),(-50,258,-1)]),('strap_2',[(55,262,1),(36,274,1),(14,290,1),(-10,308,1),(-34,325,1),(-52,335,1),(-63,337,0),(-54,332,-1),(-32,318,-1),(-8,299,-1),(12,285,-1),(30,270,-1),(44,257,-1)])):
        b=Part(nm,1.5,.9,1.4,lim=0);T=[];B=[];Ti=[];Bi=[];off=2.6 if nm[-1]=='1' else 4
        C=[q for a,c in zip(C,C[1:]) for q in((a,((a[0]+c[0])/2,(a[1]+c[1])/2,a[2])) if a[2]==c[2] else (a,))]+C[-1:]
        for i,(x,y,s_) in enumerate(C):
            a,c=np.array(C[max(i-1,0)][:2],float),np.array(C[min(i+1,len(C)-1)][:2],float);u=c-a
            if s_==0:n=np.array((0,-1.))
            else:
                u/=np.hypot(*u);n=np.array((-u[1],u[0]));n=n if n[1]<0 else -n
            for e,O,Oi in((1,T,Ti),(-1,B,Bi)):
                q=np.array((x,y),float)+n*6.3*e
                if s_:
                    L=m.ray.intersects_location([(q[0],q[1],200.*s_)],[(0,0,-s_)])[0];z=(L[:,2].max() if s_>0 else L[:,2].min()) if len(L) else 0;nr=np.array((q[0]/64*.7,0,s_));v=np.array((*q,z));nr/=np.linalg.norm(nr)
                else:L=m.ray.intersects_location([(200*np.sign(x),q[1],6.)],[(-np.sign(x),0,0)])[0];v=L[np.argmax(abs(L[:,0]))];nr=np.array((np.sign(x),0,0.))
                O.append(b.add(*(v+nr*(off if s_ else 1.2))));Oi.append(b.add(*(v-nr*1.5)))
        b.lofts([Ti,T,B,Bi],False);P.append(b)
    for p in P:      # throwing daggers lie on the chest, over the belts
        if p.name[:6]=='dagger':
            v=np.array(p.v);L=m.ray.intersects_location(np.c_[v[:,:2],np.full(len(v),200.)],np.tile((0,0,-1.),(len(v),1)),multiple_hits=False);z=np.polyfit(v[L[1],1],L[0][:,2],1);p.v=[(x,y,np.polyval(z,y)+2.6+(d-56)*.8) for x,y,d in p.v]
    return P
def tris(f):return [f] if len(f)==3 else [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]
def coords(p,n):
    v=np.array(p.v);q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.c_[SX+v[:,2],v[:,1]];return (q-VO[n])*K
ARM=('arm','sleeve','bracer','plate','hand','hidden')
def inview(p,n):
    """the side drawing shows his right side with the arm pointing at the viewer, so arms are left out of it"""
    k=base(p)
    if n=='side':return not(k in ARM or p.name.endswith('_L') or k in('pad','lame','spaulder','case','flask','pelvis','buckle','pouch'))
    return p.views[n]>0 if k in('jambiya','scabbard','guard','tail','hidden') and n!='side' else True
def sil(P,n):
    r=np.zeros(MASK[n].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f:
                for t in tris(f):cv2.fillPoly(r,[np.round(q[list(t)]*16).astype(np.int32)],1,shift=4)
    return r>0
def cont(m):
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5);return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=6):
    """pull silhouette vertices onto the painted outline"""
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in VO:
            tgt=cont(MASK[n]);tt=cKDTree(tgt);src=cKDTree(cont(sil(P,n)))
            for p in P:
                if not inview(p,n) or base(p) in('void','pelvis','buckle','dagger','strap','belt','sash','pad'):continue
                if n=='side' and base(p) not in('hood','cowl','leg','wrap','boot'):continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>3:continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<p.lim*K:mv.setdefault((id(p),i),[]).append((n,dl))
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
    for k in('bracer','hand','leg','wrap','boot','coat'):      # drawn symmetric: average both sides
        L,R=D[k+'_L'],D[k+'_R']
        for i in range(len(L.v)):
            x=(L.v[i][0]-R.v[i][0])/2;y=(L.v[i][1]+R.v[i][1])/2;d=R.v[i][2] if k!='bracer' else L.v[i][2];L.v[i]=(x,y,d);R.v[i]=(-x,y,d)
    for p in(D['coat_L'],D['coat_R']):      # both halves meet at the back seam
        for i in(13,27):p.v[i]=(0,*p.v[i][1:])
    return straps(P)

def build_tiny():
    """the sheet's own spec: about 270 triangles, one flat colour per triangle"""
    P=[]
    def ring(p,n,w,db,df,ys,rot=0,cx=0,dw=None):return [p.add(*q) for q in sect([2*pi*(i+rot)/n for i in range(n)],w,db,df,(db+df)/2 if dw is None else dw,2,ys,cx)]
    def two(p):P.append(p);P.append(p.mirror(p.name[:-1]+'R'))
    h=Part('hood');a=[h.add(*q) for q in((31,224,20),(20,185,38),(0,186,58),(-20,185,38),(-31,224,20))];b=[h.add(*q) for q in((40,217,-6),(29,168,2),(0,148.5,9),(-29,168,2),(-40,217,-6))];c=[h.add(*q) for q in((20,222,-30),(14,170,-22),(-14,170,-22),(-20,222,-30))]
    h.loft(a,b,False);h.f+=[(b[0],b[1],c[1],c[0]),(b[1],b[2],c[1]),(b[2],c[2],c[1]),(b[2],b[3],c[2]),(b[3],b[4],c[3],c[2]),(c[0],c[1],c[2],c[3])];P.append(h)
    v=Part('void',kind='single',away=(0,205,-60));q=[v.add(*q) for q in((31,224,19),(20,185,37),(0,186,50),(-20,185,37),(-31,224,19),(0,244,34))];m=v.add(0,212,20);v.fan(m,q);P.append(v)
    s=Part('cowl');r=[ring(s,6,40,-36,38,(212,214,240)),ring(s,6,64,-52,48,(262,247,275))];s.lofts(r);s.fan(s.add(0,226,0),r[0]);P.append(s)
    t=Part('torso');r=[ring(t,6,62,-40,42,(252,256,262),.5),ring(t,6,60,-28,52,(350,350,350),.5)];t.lofts(r);P.append(t)
    b=Part('sash');r=[ring(b,6,62,-30,54,(350,350,350),.5),ring(b,6,62,-30,56,(398,398,398),.5)];b.lofts(r);P.append(b)
    for sg,k in((1,'L'),(-1,'R')):
        c=Part('coat_'+k,kind='sheet',away=(0,430,8));T=[c.add(sg*x,397,d) for x,d in((3,54),(54,24),(42,-26),(0,-29))];B=[c.add(sg*x,y,d) for x,y,d in((28,535,62),(80,491,16),(58,503,-38),(10,537,-55))];c.loft(T,B,False);P.append(c)
    b=Part('pelvis');q=[b.add(*v) for v in((-30,397,10),(30,397,10),(18,508,10),(-18,508,10))];b.kind='sheet';b.away=(0,450,-50);b.f.append(tuple(q));P.append(b)
    l=Part('leg_L');r=[ring(l,4,26,-20,32,(465,465,465),.5,36),ring(l,5,40,-37,40,(548,548,548),.5,47),ring(l,4,26,-27,23,(577,577,577),.5,47)]
    l.f+=[];a,b,c=r
    l.f+=[(a[0],b[0],a[3]),(b[0],b[4],a[3]),(a[0],a[1],b[1],b[0]),(a[1],b[2],b[1]),(a[1],a[2],b[2]),(a[2],b[3],b[2]),(a[2],a[3],b[4],b[3]),(b[0],c[0],c[3],b[4]),(b[0],b[1],c[1],c[0]),(b[1],b[2],c[1]),(b[2],c[2],c[1]),(b[2],b[3],c[2]),(b[3],b[4],c[3],c[2])];two(l)
    w=Part('wrap_L');r=[ring(w,4,25,-26,20,(576,576,576),.5,48),ring(w,4,17,-26,14,(655,655,655),.5,55)];w.lofts(r);two(w)
    b=Part('boot_L');q=[b.add(*v) for v in((42,650,-23),(70,650,-23),(41,687,-24),(74,687,-24),(56,646,14),(48,687,55),(88,687,55),(74,667,58))];b.f+=[(q[0],q[2],q[3],q[1]),(q[0],q[4],q[2]),(q[2],q[4],q[7]),(q[2],q[7],q[5]),(q[1],q[3],q[4]),(q[3],q[7],q[4]),(q[3],q[6],q[7]),(q[5],q[7],q[6]),(q[2],q[5],q[6],q[3])];two(b)
    a=Part('sleeve_L');tr=lambda p,t_,b_,d,h_:[p.add(*t_,d),p.add(*b_,d-h_),p.add(*b_,d+h_)]
    r=[tr(a,(50,240),(58,312),-6,34),tr(a,(108,290),(76,322),-6,32)];a.lofts(r);two(a)
    a=Part('arm_L');r=[tr(a,(100,284),(76,316),-6,24),tr(a,(139,328),(117,362),-4,22)];a.lofts(r);two(a)
    a=Part('bracer_L');r=[tr(a,(140,318),(114,360),-3,25),tr(a,(189,382),(162,394),-1,17)];a.lofts(r);two(a)
    a=Part('hand_L');r=[tr(a,(183,377),(158,388),-1,14)];n=a.add(210,432,0);a.fan(n,r[0]);t_=[a.add(*q) for q in((168,392,10),(186,404,16),(177,420,28))];u=a.add(176,398,2);a.f.append(tuple(t_));a.fan(u,t_[::-1]);two(a)
    for nm,sg,T,Lo in(('spaulder',1,((50,225),(90,242)),((44,262),(84,262))),('lame',1,((84,246),(117,296)),((68,268),(92,298))),('pad',-1,((44,240),(83,247)),((47,266),(74,264)))):
        p=Part(nm,kind='sheet',away=(sg*62,290,-6));t_=[p.add(sg*x,y,-6) for x,y in T];f=[p.add(sg*x,y,30) for x,y in Lo];k=[p.add(sg*x,y,-42) for x,y in Lo];p.f+=[(t_[0],t_[1],f[1],f[0]),(t_[1],t_[0],k[0],k[1]),(t_[1],k[1],f[1])];p.kind='single';P.append(p)
    c=Part('cape',kind='sheet',away=(40,330,60));g=[[c.add(*q) for q in w] for w in(((37,256,-42),(76,256,-44)),((39,350,-32),(95,350,-74)),((39,392,-36),(84,411,-62),(109,447,-80),(121,420,-90)))];c.f+=[(g[0][0],g[0][1],g[1][1],g[1][0]),(g[1][0],g[1][1],g[2][1],g[2][0]),(g[1][1],g[2][3],g[2][2],g[2][1])];P.append(c)
    def spike(nm,Q):
        p=Part(nm);r=[[p.add(x-nx*w,y-ny*w,d),p.add(x+nx*w,y+ny*w,d),p.add(x,y,d+h_)] for x,y,d,nx,ny,w,h_ in Q[:-1]];p.lofts(r);p.f.append(tuple(r[0]));p.fan(p.add(*Q[-1]),r[-1]);P.append(p)
    spike('jambiya',[(-20,352,55,.9,.3,5,7),(-46,408,52,.9,.35,13,8),(-98,450,-14)]);spike('scabbard',[(49,355,-34,-.5,.8,5,-7),(-34,415,-45,-.5,.85,12,-9),(-107,450,-62)]);spike('hidden',[(128,358,19,.8,-.6,6,5),(158,392,20,.8,-.55,7,5),(215,460,20)])
    return P
