"""Wolf pup - geometry and painted texture. No sheet: designed to match ../wolf.
Units: 300 = ear tips. x: + = its left | u: up, 0 = ground | d: + = forward. Helpers come from ../wolf/src."""
import os,sys,cv2,numpy as np
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';sys.path.insert(0,ROOT+'../wolf/src')
import geo as W,bake as WB
GY=968.5;SX=W.SX;pi=np.pi
def add(p,x,u,d):return p.add(x,GY-u,d)
def ring(p,d0,top,d1,bot,w,mid=.5,n=14,pw=2.2):
    """cross-section leaning from (d0,top) to (d1,bot); mid = height of the widest point"""
    r=[];c=bot+(top-bot)*mid
    for i in range(n):
        a=2*pi*i/n;k=W.spow(np.cos(a),2/pw) if abs(np.cos(a))>1e-9 else 0;s=W.spow(np.sin(a),2/pw) if abs(np.sin(a))>1e-9 else 0
        u=c+(top-c if k>0 else c-bot)*k;r.append(add(p,w*s,u,d1+(d0-d1)*(u-bot)/(top-bot)))
    return r
def fur(p,L,sink=9,k=1.):
    for c,t,w in L:W.tuft(p,(c[0],GY-c[1],c[2]),(t[0],GY-t[1],t[2]),w*k,sink)
def leg(p,*L):W.lofts(p,[W.legring(p,GY-u,xi,xo,a+SX,b+SX,8) for u,xi,xo,a,b in L])
def paw(p,*L):W.paw(p,[(d+SX,GY-t,xi,xo,GY) for d,t,xi,xo in L],0)
EYE=(33.,207.)
def build():
    P=[]
    p=W.Part('body');W.lofts(p,[ring(p,*q) for q in((-100,130,-96,98,20),(-84,146,-82,78,39),(-54,153,-54,66,48),(-14,151,-12,61,50),(26,155,26,58,51),(54,168,62,64,49),(68,190,88,86,45),(78,206,104,118,42))])
    fur(p,[((0,163,40),(0,178,22),17),((0,146,-34),(0,160,-52),14),((0,88,80),(0,62,93),17)],14);fur(p,W.both([((17,104,80),(20,78,96),15),((40,100,-84),(44,82,-103),13),((40,128,56),(57,110,48),13)]),12);P.append(p)
    p=W.Part('head');W.lofts(p,[ring(p,d,t,d,b,w,m) for d,t,b,w,m in((30,222,176,20,.5),(44,240,162,42,.5),(62,257,149,61,.45),(88,266,145,69,.44),(110,261,146,66,.45),(125,250,149,58,.46),(136,233,152,47,.5),(145,213,155,33,.6),(156,202,157,26,.6),(168,198,159,21,.6),(177,194,162,15,.6),(183,189,167,8,.6))])
    fur(p,W.both([((58,192,84),(84,177,68),17),((52,172,90),(70,152,76),15),((10,258,100),(17,277,88),9)]),12);fur(p,[((0,259,102),(-2,282,86),11)],12);P.append(p)
    p=W.Part('nose');W.lofts(p,[[add(p,x,u,d) for x,u in((-w*.7,b),(w*.7,b),(w,b*.6+a*.4),(w*.4,a),(-w*.4,a),(-w,b*.6+a*.4))] for d,w,a,b in((176,8,182,197),(186,9.5,181,197),(191,6,184,194))]);P.append(p)
    q=[(56,295),(65,291),(71,264),(57,232),(38,244),(24,258),(42,284)]
    p=W.Part('ear_R');D=(84,84,84,82,96,98,90);f=[add(p,-x,u,d) for (x,u),d in zip(q,D)];b=[add(p,-x,u,d) for (x,u),d in zip(q,(80,80,62,62,64,72,80))];p.fan(add(p,-54,264,84),f);p.fan(add(p,-50,262,58),b);p.loft(f,b);P+=[p,p.mirror('ear_L')]
    p=W.Part('forepaw_R');paw(p,(27,24,17,43),(37,29,14,46),(60,27,13,48),(72,21,14,47),(79,13,17,44),(81,6,20,41));P+=[p,p.mirror('forepaw_L')]
    p=W.Part('foreleg_R');leg(p,(132,8,38,24,70),(108,8,50,22,74),(82,11,48,26,68),(58,15,44,31,62),(36,17,43,32,59),(20,18,42,33,60));P+=[p,p.mirror('foreleg_L')]
    p=W.Part('hindpaw_R');paw(p,(-100,22,17,43),(-90,26,14,46),(-66,25,13,48),(-55,20,14,47),(-48,13,17,44),(-46,6,20,41));P+=[p,p.mirror('hindpaw_L')]
    p=W.Part('hindleg_R');leg(p,(134,8,34,-84,-34),(110,8,50,-97,-24),(84,10,53,-100,-24),(64,15,49,-97,-42),(46,18,44,-101,-60),(32,18,43,-98,-66),(18,18,42,-95,-64));P+=[p,p.mirror('hindleg_L')]
    p=W.Part('tail');T=[(-84,122,13,13),(-106,126,20,20),(-132,138,25,25),(-154,158,24,24),(-170,182,16,16)];c=np.array([t[:2] for t in T]+[(-178,208)],float);rs=[]
    for i,(d,u,r,w) in enumerate(T):
        t=c[min(i+1,5)]-c[max(i-1,0)];t/=np.linalg.norm(t);rs.append([add(p,w*np.sin(a),u+t[0]*-r*np.cos(a),d+t[1]*r*np.cos(a)) for a in np.arange(9)*2*pi/9])
    W.lofts(p,rs,(1,0));p.fan(add(p,0,208,-178),rs[-1]);fur(p,[((0,122,-126),(0,122,-151),15),((0,146,-160),(0,156,-186),15),((0,164,-140),(0,186,-148),13)]);fur(p,W.both([((17,150,-152),(28,170,-164),13)]));P.append(p)
    p=W.Part('fern',kind='card')
    for a,b,l in(((-52,150),(-72,176),13),((-46,150),(-42,180),12)):W.frond(p,(a[0]+SX,GY-a[1]),(b[0]+SX,GY-b[1]),5,l,2.6,-16,-7)
    P.append(p);return P
# ---------------------------------------------------------------- paint
sm=lambda v,a,b:np.clip((v-a)/(b-a),0,1)**2*(3-2*np.clip((v-a)/(b-a),0,1))
C=lambda *q:np.array(q,float)      # BGR
def over(c,col,a):a=np.clip(a,0,1)[:,None];return c*(1-a)+np.asarray(col,float)*a
def ell(x,y,cx,cy,rx,ry,soft=.35):r=np.hypot((x-cx)/rx,(y-cy)/ry);return .5-(r-1)*min(rx,ry)/soft
def blob(a,b,ca,cb,r,seed):      # ragged moss patch
    t=np.arctan2(b-cb,a-ca);s=np.random.RandomState(seed).rand(6)*6.3;q=1+.16*np.sin(3*t+s[0])+.13*np.sin(7*t+s[1])+.1*np.sin(13*t+s[2]);return .5-(np.hypot(a-ca,(b-cb)*1.35)/q-r)/.5
def paint(name,X,n,rnd):
    """X: points (x,u,d), n: facet normal, rnd: per-facet number 0..1 -> BGR"""
    x,u,d=X.T;ax=abs(x);l=n@(C(-.25,.8,.45)/np.linalg.norm((-.25,.8,.45)));N=len(x)
    if name=='nose':return np.tile(C(62,54,52)*(.75+.5*max(l,0)),(N,1))
    if name=='fern':return np.tile(C(56,130,102)*(.85+.3*rnd),(N,1))
    t=np.full(N,.66+.26*l+(rnd-.5)*.2)
    if name=='body':t-=.16*sm(u,112,140);t+=.12*(1-sm(u,72,96))
    if name=='head':t-=.15*sm(u+.25*(ax-20),222,240);t+=.16*(1-sm(u,186,200))*sm(d,70,100)
    if name=='tail':t-=.12*(1-sm(d,-168,-150))*0-.1*(1-sm(d,-172,-158))
    if 'paw' in name or 'leg' in name:t+=.12*(1-sm(u,50,80))
    t=np.clip(t,0,1)[:,None];c=C(178,162,154)*(1-t)+C(251,252,253)*t
    warm=np.zeros(N)
    if name=='head':warm=(1-sm(u,184,198))*sm(d,96,130)*.8
    if 'leg' in name or 'paw' in name:warm=(1-sm(u,40,72))*.7
    if name=='body':warm=(1-sm(u,66,84))*.6
    c*=1-warm[:,None]*(1-C(.925,.972,1.))
    M=lambda a:over(c,C(58,150,128)*(.82+.4*rnd),a)      # moss, tinted per facet
    if name=='body':
        w_=ax+(152-u)*.75      # unrolled over the back, so the patches do not smear down the flanks
        for s_ in(1,-1):
            for a_,d_,r_ in((20,-52,21),(30,16,16),(62,-20,7)):c=M(blob(w_,d,a_,d_,r_,int(a_+2+s_))*(x*s_>0)*(u>70))
    if name[:3]=='ear' and n[2]>.35:
        k=np.minimum(ell(ax,u,53,262,11,24,2.),1);c=over(c,C(204,208,234)*(.93+.1*rnd),k)
    if name=='head' and n[2]>-.2:
        f=d>100;a=ax-EYE[0];b=u-EYE[1];s=np.sign(x)
        c=over(c,C(253,254,255),ell(a,b,-3,18.5,8,3.6,2.)*f)                                     # brow spot
        c=over(c,C(226,214,250),ell(a,b,12,-19,8.5,4.6,5.)*.75*f)                                 # blush
        lid=4.2-.026*(a+1)**2-.06*a                                                                   # upper lid: lowered over the iris, relaxed and slightly sleepy
        ink=C(48,38,44);A=lambda e,q:np.minimum(e,(lid+q-b)/.35+.5)*f
        c=over(c,ink,A(ell(a,b,0,0,13.2,13.2),2.3))
        g=sm(b,-10,8)[:,None];k=np.clip(A(ell(a,b,0,-.6,11.7,11.6),0),0,1)[:,None];c=c*(1-k)+(C(104,206,214)*(1-g)+C(44,104,124)*g)*k
        c=over(c,ink,A(ell(a,b,-.4,-.3,8.7,9.4),0));c=over(c,C(255,255,255),A(ell(x,u,s*EYE[0]-3.8,EYE[1]-.2,3.2,3.2),0));c=over(c,C(255,255,255),ell(x,u,s*EYE[0]+4.2,EYE[1]-6.2,1.7,1.7)*f)
        c=over(c,C(150,140,142),np.minimum(.5-(abs(b-lid-5.4)-.45)/.5,.8)*(abs(a+.5)<9)*f)                # lid crease
        um=170+.0125*(d-164)**2;c=over(c,C(70,58,66),(.5-(abs(u-um)-.75)/.4)*(d>143)*(ax>.6));c=over(c,C(70,58,66),(.5-(ax-.7)/.35)*(d>170)*(u>170+.0125*(d-164)**2))   # closed, smiling mouth
    if 'paw' in name:
        q=30.5;fr=d>(56 if name[:4]=='fore' else -70);k=np.minimum.reduce([abs(ax-q-o) for o in(-8.5,0,8.5)]);c=over(c,C(120,110,112),(.5-(k-.6)/.35)*fr*(u<21)*(u>2)*(n[2]>.2))
    return c
def bake(P,TR,size):
    tex=np.zeros((size,size,3),np.float32);done=np.zeros((size,size),bool);best=np.full((size,size),-9.);R=np.random.RandomState(7).rand(len(TR))
    for k,(pi_,t,uv,Nn) in enumerate(TR):
        p=P[pi_];r=WB.raster(np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5],(size,size))
        if r is None:continue
        X,Y,B=r;mn=B.min(-1);q=uv*size;e1,e2=q[1]-q[0],q[2]-q[0];h=abs(e1[0]*e2[1]-e1[1]*e2[0])/max(np.linalg.norm(q[(i+1)%3]-q[i]) for i in range(3));m=(mn>-min(1/max(h,.5),.6))&(mn>best[Y,X])
        if not m.any():continue
        b=np.clip(B[m],0,1);b/=b.sum(-1,keepdims=True);V=np.array([p.v[i] for i in t],float);V[:,1]=GY-V[:,1];n=np.cross(V[1]-V[0],V[2]-V[0]);n/=np.linalg.norm(n)+1e-9;n=n*(1 if n@Nn.mean(0)>=0 else -1)
        tex[Y[m],X[m]]=paint(p.name,b@V,n,R[k]);best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    return np.clip(WB.fill(tex,done),0,255)
