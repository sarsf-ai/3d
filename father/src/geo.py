"""Brida's father - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = his left | y: sheet Y (down, ground=1031) | d: depth, + = forward (side-view X - 1000)"""
import os,cv2,numpy as np
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=1.344;CX=518.5;BX=1540.;VO={'front':(190,195),'side':(910,195),'back':(1210,195)}
MASK={n:cv2.imread(S+n+'.png',-1)[...,3]>0 for n in VO}
class Part:
    def __init__(s,name,side=(1,0),bias=(1,1,1),kind='closed'):
        s.name=name;s.v=[];s.sc=[];s.f=[];s.side=side;s.bias=bias;s.kind=kind
    def add(s,x,y,d,sc=None):
        s.v.append((float(x),float(y),float(d)));s.sc.append(sc if sc else (1000+d,y));return len(s.v)-1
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
    P=[]
    # ------------------------------------------------------------ HEAD (skull, face relief and beard in one shell)
    h=Part('head',bias=(3.0,1,1));ang=around([0,10,24,42,64,92,126])
    #   yb  ys  yf   w  dw  df  dc  db   (df: face plane, dc: centre line)
    R=[(214,213,213,25,5,40,43,-12),(222,222,221,35.5,4,50,53,-30),(233,232,231,42,2,58,61,-40),(247,245,242,47.5,0,56,58,-45),
       (262,262,257,48,-2,57,58.5,-50),(274,269,268.5,45.5,-2,60,62.5,-47),(283,277,277,42,-1,54,60.5,-44),(291,286,287,41,1,55,64.5,-42),
       (299,294,298.5,40.5,3,56,70,-40),(305,302,303.5,41,5,57.5,60,-38),(310,310,311,42,8,62,65,-37),(313,318,319,43,11,57,59,-36),
       (318,327,331,39,17,59,63.5,-30),(327,338,344,31,24,57,64,-6),(337,347,353.5,17,34,54,61,14)]
    rg=[]
    for k,(yb,ys,yf,w,dw,df,dc,db) in enumerate(R):
        r=[]
        for i,(x,y,d) in enumerate(sect(ang,w,db,df,dw,2.15,(yb,ys,yf))):
            if abs(ang[i])<1.3:
                d+=(dc-df)*np.exp(-(x/(7. if 5<k<10 else 14.))**2)
                if k==6:d-=2.5*np.exp(-((abs(x)-19)/9)**2)      # eye sockets
            if 3<=k<=10 and i in(2,3,4,10,11,12):          # hairline column sits exactly where front and side art both draw it
                hx=I(yf,[(242,33.5),(257,33),(268,36),(287,36),(298,31.5),(311,26)]);hd=I(yf,[(242,25),(257,27),(268,20),(287,19),(298,26),(311,36)]);sg=np.sign(x);j=min(i,14-i)
                x,d={2:(sg*hx*.62,d*.8+(hd+16)*.2),3:(sg*hx,hd),4:(sg*(hx+(w-hx)*.72),(hd+dw)/2)}[j]
            r.append(h.add(x,y,d))
        rg.append(r)
    h.fan(h.add(0,207.5,4),rg[0])
    for a,b in zip(rg,rg[1:]):h.loft(a,b)
    h.fan(h.add(0,357.5,55),rg[-1]);P.append(h)
    e=Part('ear_L',bias=(1,1.3,1))
    o=[e.add(*q) for q in((44,270.5,-4),(48.5,276,-9),(49.5,284,-11),(45,295,-5),(40,302.5,1),(38,297,7),(40,276,6))]
    e.fan(e.add(45,285,0),o);e.fan(e.add(41.5,286,-6),o[::-1]);P+=[e,e.mirror('ear_R')]
    n=Part('neck',bias=(1.4,1,1));A8=around([0,45,90,135])
    r=[[n.add(*q) for q in sect(A8,*a)] for a in((25,-32,30,0,2,(304,312,335)),(28,-37,32,-2,2,(335,342,360)),(33,-42,42,-3,2,(345,352,384)))]
    n.loft(r[0],r[1]);n.loft(r[1],r[2]);P.append(n)
    c=Part('collar',bias=(1.3,1,1),kind='shell')
    T=[(24,366,44.5),(28,350,34),(36,336,14),(39.5,328.5,-8),(26,323,-31),(0,321.5,-36)];B=[(36,362,48),(51.5,378,44),(53,358,20),(49,341.5,-10),(32,337,-37),(0,336,-44)]
    fl=lambda Q:Q+[(-x,y,d) for x,y,d in Q[-2::-1]]
    a=[c.add(*q) for q in fl(T)];b=[c.add(*q) for q in fl(B)];c.loft(a,b,False);P.append(c)
    # ------------------------------------------------------------ TORSO (shirt, vest and bib)
    t=Part('torso',bias=(1.15,1,1));A=around([0,20,42,66,90,116,146])
    r=[[t.add(*q) for q in sect(A,*a)] for a in((38,-40,38,-8,2,(338,342,364)),(78,-55,48,-10,2.3,(350,353,374)),(80,-68,54,-8,2.4,(376,378,390)),(80,-77,59,-6,2.5,(405,406,407)),
       (80.5,-77,68,-4,2.5,(407,408,409)),(81.5,-77,73,0,2.5,(431,431,431)),(86,-70,77.5,4,2.4,(454,454,453)),(89.5,-66,80,7,2.35,(471,471,472)),(84,-59,82.5,9,2.3,(500,500,502)),(89.5,-58,84.5,10,2.3,(530,530,531)),(84,-56,80,10,2.3,(552,552,556)))]
    for a,b in zip(r,r[1:]):t.loft(a,b)
    t.fan(t.add(0,341,-2),r[0]);P.append(t)
    # ------------------------------------------------------------ SLEEVES / ARMS (measured on his left, mirrored)
    def aring(p,top,bot,dc,hd,sy,n=6,flat=2.2,sc=None):
        c=(np.array(top)+bot)/2;h=(np.array(top)-bot)/2;r=[];sx=(sc if sc is not None else dc)+1000
        for i in range(n):
            a=2*pi*i/n;k,m=cos(a),sin(a);q=c+h*(spow(k,2/flat) if abs(k)>1e-9 else 0);o=hd*(spow(m,2/flat) if abs(m)>1e-9 else 0)
            r.append(p.add(q[0]-CX,q[1],dc+o,(sx+o,sy)))
        return r
    out=(.59,.8);s=Part('sleeve_L',side=out)
    r=[aring(s,*q,n=8) for q in(((588,352),(600,456),-12,36,366),((628,366.5),(612.5,450),-15,42,388),((663,405),(643,476),-19,42,424),((689,428),(658,480),-21,37,441),((702,444),(672,489),-25,28,462))]
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P+=[s,s.mirror('sleeve_R')]
    s=Part('cuff_L',side=out)
    r=[aring(s,*q,n=8) for q in(((690,434),(660,477),-24,30,446),((700,432),(657,488),-24,35,452),((718,450),(677,501.5),-26,34.5,478),((717.5,459),(684,499),-26,33,488),((709,466),(691,491),-25,20,484))]
    for a,b in zip(r,r[1:]):s.loft(a,b)
    P+=[s,s.mirror('cuff_R')]
    a_=Part('arm_L',side=out)
    r=[aring(a_,*q) for q in(((716,458),(683.5,498),-25,27,482),((739,475),(707,515),-19,28,503),((781,521),(765,540),-2,17,536))]
    k=aring(a_,(795,532),(772,553),8,22,566,6,3);g=aring(a_,(816,548.5),(806,561.5),13,21,585,6,3);z=aring(a_,(839,586),(823,584),14,17,600,6,3)
    r+=[k,g,z]
    for a,b in zip(r,r[1:]):a_.loft(a,b)
    a_.f.append(tuple(z))
    q0=[a_.add(x-CX,y,d,(1000+d,y)) for x,y,d in((768,545,16),(790,547,18),(790,549,34),(768,547,32))];q1=[a_.add(x-CX,y,d,(1000+d,y)) for x,y,d in((785,580,24),(795.5,574,25),(795,573,36),(785,579,35))]
    a_.loft(q0,q1);a_.f.append(tuple(q1));P+=[a_,a_.mirror('arm_R')]
    # ------------------------------------------------------------ TROUSERS
    p=Part('pelvis',bias=(.6,1,1.2));A12=around([0,30,60,90,120,150])
    r=[[p.add(*q) for q in sect(A12,*a)] for a in((80,-55,56,8,2.3,(546,550,555)),(82,-60,58,6,2.3,(600,600,600)),(85.5,-60,58,4,2.35,(638,638,638)),(86.5,-51,54,2,2.4,(668,666,666)))]
    for a,b in zip(r,r[1:]):p.loft(a,b)
    p.f.append(tuple(r[-1]));P.append(p)
    l=Part('leg_L');r=[]
    for y,xi,xo,db,df in((645,4,79,-46,46),(700,4.5,86,-50,50),(780,11.5,85.5,-45,42),(806,12.5,87.5,-43.5,39),(828,16.5,84.5,-50,34),(872,10.5,92.5,-63,26.5),(895,19.5,82,-54,18)):
        r.append([l.add((xi+xo)/2+(xo-xi)/2*x,yy,d) for x,yy,d in sect(A8,1,db,df,(db+df)/2,2.3,(y,y,y+(1.5 if y>890 else 0)))])
    for a,b in zip(r,r[1:]):l.loft(a,b)
    P+=[l,l.mirror('leg_R')]
    u=Part('fold_L');r=[]
    for y,xi,xo,db,df,yf in((893,19,83.5,-55,19,896),(926,15,88,-60,21,932),(925,24,78,-50,10,930)):
        r.append([u.add((xi+xo)/2+(xo-xi)/2*x,yy,d) for x,yy,d in sect(A8,1,db,df,(db+df)/2,2.6,(y,y+2,yf))])
    for a,b in zip(r,r[1:]):u.loft(a,b)
    P+=[u,u.mirror('fold_R')]
    b=Part('boot_L');r=[]
    for y,xi,xo,db,df in((920,24,79,-51,10),(961,29,74,-47.5,8.5),(971,25,77,-50,10.5),(982,29,73.5,-48,13)):
        r.append([b.add((xi+xo)/2+(xo-xi)/2*x,yy,d) for x,yy,d in sect(A8,1,db,df,(db+df)/2,2.4,(y,y,y))])
    for a,c_ in zip(r,r[1:]):b.loft(a,c_)
    rs=[]
    for d,yt,ti,to,xi,xo,ys in((-53,984,34,68,28,78,1006),(-20,979,30,73,26.5,81,1004),(12,975,33,71,26.5,86,1003),(40,994.5,36,80,27,94,1007),(69,1000,42,84,35,97,1008),(77,1022,47,86,42,94,1024)):
        rs.append([b.add(*q) for q in((xi,1031,d),(xi,ys,d),(ti,yt,d),(to,yt,d),(xo,ys,d),(xo,1031,d))])
    for a,c_ in zip(rs,rs[1:]):b.loft(a,c_)
    b.f+=[tuple(rs[0]),tuple(rs[-1])];P+=[b,b.mirror('boot_R')]
    # ------------------------------------------------------------ APRON SKIRT
    def ap(name,o,bias):
        a=Part(name,bias=bias,kind='front');rows=[]
        for ye,ym,yc,w,de,dm,dc in((556,556,558,84,14,64,80),(600,600,600,91,15,67,82),(643,643,643,96.5,16,68,83),(706,708,712,101.5,16.5,69,84),(770,779,787,107.5,17,70.5,85)):
            rows.append([a.add(f*w,y,d-o) for f,y,d in((-1,ye,de),(-.88,(ye+ym)/2,(de+dm)/2+5),(-.67,ym,dm),(-.3,yc+(ym-yc)*.45,dc-5),(0,yc,dc),(.3,yc+(ym-yc)*.45,dc-5),(.67,ym,dm),(.88,(ye+ym)/2,(de+dm)/2+5),(1,ye,de))])
        for p_,q in zip(rows,rows[1:]):a.loft(p_,q,False)
        return a
    P.append(ap('apron',0,(1.35,1,0)));li=ap('lining',1.2,(0,0,1));li.kind='lining';P.append(li)
    # ------------------------------------------------------------ BELT + BUCKLE
    b=Part('belt',bias=(1.2,1,1),kind='belt');A16=around([0,20,42,66,90,114,138,160]);r=[]
    for (dx,yb,ys,yf) in((0,545,548.5,554),(4,545,548.5,554),(4,565.5,571,583),(0,565.5,571,583)):
        r.append([b.add(*q) for q in sect(A16,84+dx,-56-dx,80+dx*.7,10,2.35,(yb,ys,yf))])
    for a,c_ in zip(r,r[1:]):b.loft(a,c_)
    P.append(b)
    def box(name,x0,x1,y0,y1,d0,d1,bias=(2,.6,0)):
        q=Part(name,bias=bias);f=[q.add(*v) for v in((x0,y0,d1),(x1,y0,d1),(x1,y1,d1),(x0,y1,d1))];g=[q.add(*v) for v in((x0,y0,d0),(x1,y0,d0),(x1,y1,d0),(x0,y1,d0))]
        q.f.append(tuple(f));q.loft(f,g);return q
    P.append(box('buckle',-21,22,551.5,588.5,78,86.5))
    # ------------------------------------------------------------ KEY RING + KEYS (hang off the belt, his right)
    k=Part('keys',bias=(3,0,0));c0=np.array((-56.,0,66.));ux=np.array((.86,0,.5));uz=np.array((-.5,0,.86))
    def kp(X,Y,o):   # X: front-view sheet x
        t=(X-CX-c0[0])/ux[0];q=c0+ux*t+uz*o;return k.add(q[0],Y,q[2])
    def slab(pts,o0,o1):
        f=[kp(x,y,o1) for x,y in pts];g=[kp(x,y,o0) for x,y in pts];k.f.append(tuple(f));k.loft(f,g)
    ro,ri=[],[]
    for i in range(8):
        a=2*pi*(i+.5)/8;ro.append((462+17*sin(a),608-18*cos(a)));ri.append((462+12.5*sin(a),608-13.5*cos(a)))
    for i in range(8):j=(i+1)%8;slab([ro[i],ro[j],ri[j],ri[i]],5,9)
    slab([(460.5,551),(471,551),(469,586),(467,598),(457,598),(459.5,586)],2,8)
    slab([(448,620),(459,617),(464,628),(458,637),(451,638),(446,630)],7,11);slab([(462,619),(471,619),(475,628),(470,636),(463,634)],5,9)
    slab([(451,636),(457,637),(448.5,673.5),(443,671)],7,11);slab([(451,656),(458,658),(456,670),(449,669)],7.5,10.5)
    slab([(464,634),(470.5,634),(472.5,674.5),(465.5,674.5)],5,9);slab([(471,657),(479,657),(480,670),(472,670.5)],5.5,8.5);P.append(k)
    # ------------------------------------------------------------ TOWEL, POUCH, BOW
    w=Part('towel',bias=(1,1.2,0));r=[]
    for xo,xi,d0,d1,yo,yi in((-94,-82,4,33,583,583),(-101,-81,0,37,594,592),(-111,-81,-8,40,640,644),(-120,-82,-15,43,684,707)):
        r.append([w.add(*q) for q in((xi,yi,d0+4),(xo,yo,d0),(xo+1,(yo+yi)/2+4,(d0+d1)/2),(xo+9,yi-3,d1),(xi,yi,d1))])
    for a,c_ in zip(r,r[1:]):w.loft(a,c_)
    w.f+=[tuple(r[0]),tuple(r[-1])];P.append(w)
    p=Part('pouch',bias=(1.6,0,1));n1=np.array((.72,-.69));nn=np.array((.69,.72))
    def pr(y,x1,W,T,d1,o=0):
        P1=np.array((x1,d1),float)+nn*o;P2=P1+n1*W;return [p.add(q[0],y+dy,q[1]) for q,dy in((P1-nn*T,1),(P1,3),(P2,-4),(P2-nn*T,-4))]
    r=[pr(576,79,43,17,58),pr(583,80,45,20,59),pr(634,92,43,22,63),pr(641,93,40,19,62)];p.f+=[tuple(r[0]),tuple(r[-1])]
    for a,c_ in zip(r,r[1:]):p.loft(a,c_)
    fl_=[pr(y,x,W,0,d,2.4)[1:3] for y,x,W,d in((575,78,44,58),(584,79.5,46.5,59.5),(601,84,46.5,60.5))]
    p.loft(fl_[0],fl_[1],False);p.loft(fl_[1],fl_[2],False);P.append(p)
    w=Part('bow',bias=(0,.8,2),kind='bow')
    for s in(1,-1):
        for pts in(((5,543,-61),(12,546,-66),(35.5,578,-77),(25,590,-76),(19,574,-70),(8,560,-63)),((2,558,-63),(9,558,-63),(27.5,628,-70),(14,637.5,-73))):
            f=[w.add(s*x,y,d) for x,y,d in pts];g=[w.add(s*x,y,d+4) for x,y,d in pts];w.f.append(tuple(f));w.loft(f,g);w.f.append(tuple(g))
    f=[w.add(x,y,-71) for x,y in((-10,540),(10,540),(7,560),(-7,560))];g=[w.add(x,y,-58) for x,y in((-10,540),(10,540),(7,560),(-7,560))];w.f.append(tuple(f));w.loft(f,g);P.append(w)
    return P
def coords(p,n):
    v=np.array(p.v);q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.array(p.sc,float)
    return (q-VO[n])*K
def inview(p,n):return not(n=='side' and (p.name=='pouch' or p.name.endswith('_L'))) and not(n!='back' and p.name=='lining')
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
                if not inview(p,n) or p.name in('keys','buckle','collar','lining','neck'):continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2 or (p.name[:3]=='leg' and p.v[i][1]<660) or (p.name[:3]=='sle' and i>=len(p.v)-8):continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<lim:mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            arm=p.name[:3] in('arm','sle','cuf')
            for i in range(len(p.v)):
                m=mv.get((id(p),i))
                if not m:continue
                x,y,d=p.v[i];sx,sy=p.sc[i];fb=[(dl[0]*(1 if n=='front' else -1),dl[1]) for n,dl in m if n!='side'];sd=[dl for n,dl in m if n=='side']
                if fb:a=np.mean(fb,0)*.6;x+=a[0];y+=a[1]
                if sd:
                    d+=sd[0][0]*.6;sx+=sd[0][0]*.6
                    if arm:sy+=sd[0][1]*.6
                    elif not fb:y+=sd[0][1]*.4
                p.v[i]=(x,y,d);p.sc[i]=(sx,sy) if arm else (1000+d,y)
    return P
def build():
    P=snap(build0());D={p.name:p for p in P}
    for k in('ear','sleeve','cuff','arm','leg','fold','boot'):
        L,R=D[k+'_L'],D[k+'_R']
        for i in range(len(L.v)):
            x=(L.v[i][0]-R.v[i][0])/2;y=(L.v[i][1]+R.v[i][1])/2;d=R.v[i][2];L.v[i]=(x,y,d);R.v[i]=(-x,y,d);L.sc[i]=R.sc[i]
        R.f=[t for f in R.f for t in([f] if len(f)==3 else [(f[0],f[a],f[a+1]) for a in range(1,len(f)-1)])];L.f=[tuple(reversed(t)) for t in R.f]
    A,Li=D['apron'],D['lining'];Li.v=[(x,y,d-1.2) for x,y,d in A.v];Li.sc=[(1000+d,y) for _,y,d in Li.v]
    return P
def build_tiny():
    """the sheet's own spec: about 120 triangles, one flat colour per triangle"""
    P=[]
    def ring(p,n,w,db,df,ys,rot=0,cx=0):
        return [p.add(cx+x,y,d) for x,y,d in sect([2*pi*(i+rot)/n for i in range(n)],w,db,df,(db+df)/2,2,ys)]
    h=Part('head');r=[ring(h,5,50,-46,60,(236,238,240),.5),ring(h,5,50,-46,64,(300,298,303),.5)];h.fan(h.add(0,207,4),r[0]);h.loft(*r);h.fan(h.add(0,357,54),r[1]);P.append(h)
    t=Part('torso');r=[ring(t,6,92,-60,50,(345,352,372),.5),ring(t,6,96,-70,86,(470,470,470),.5),ring(t,6,94,-60,86,(650,606,575),.5)]
    t.loft(r[0],r[1]);t.loft(r[1],r[2]);c=t.add(0,338,-5);t.fan(c,r[0]);P.append(t)
    a=Part('apron',kind='front');T=[a.add(*q) for q in((-88,570,14),(0,575,84),(88,570,14))];B=[a.add(*q) for q in((-107,771,17),(0,787,88),(107,771,17))];a.loft(T,B,False);P.append(a)
    l=Part('leg_L');r=[ring(l,4,42,-52,28,(560,560,560),.5,44),ring(l,4,49,-64,34,(893,893,893),.5,51)];r+=[ring(l,4,36,-54,16,(955,955,955),.5,51)];l.loft(r[0],r[1]);l.loft(r[1],r[2]);P+=[l,l.mirror('leg_R')]
    b=Part('boot_L');q=[b.add(*v) for v in((24,940,-54),(78,940,-54),(24,1031,-54),(88,1031,-54),(50,932,16),(30,1031,77),(97,1031,77),(60,1000,72))]
    b.f+=[(q[0],q[2],q[3],q[1]),(q[0],q[4],q[2]),(q[2],q[4],q[7]),(q[2],q[7],q[5]),(q[1],q[3],q[4]),(q[3],q[7],q[4]),(q[3],q[6],q[7]),(q[5],q[7],q[6])];P+=[b,b.mirror('boot_R')]
    a=Part('arm_L',side=(.59,.8));O=lambda x,y,d,dy:a.add(x-CX,y,d,(1000+d,dy))
    r=[[O(596,350,-14,360),O(604,452,-50,400),O(604,452,26,400)],[O(717,452,-24,470),O(676,500,-52,470),O(676,500,8,470)],[O(784,522,0,535),O(766,541,-14,535),O(766,541,20,535)]]
    a.loft(r[0],r[1]);a.loft(r[1],r[2]);tip=O(836,586,14,598);a.fan(tip,r[2]);P+=[a,a.mirror('arm_R')]
    return P
