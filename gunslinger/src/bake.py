"""projects the sheet art onto the mesh texture. worker: python3 bake.py job.pkl out.npy"""
import cv2,numpy as np,geo
from scipy import ndimage as nd
K=geo.K
def tris(f):return [f] if len(f)==3 else [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]
def raster(q,shape):
    x0,y0=np.maximum(np.floor(q.min(0)).astype(int)-1,0);x1,y1=np.minimum(np.ceil(q.max(0)).astype(int)+2,(shape[1],shape[0]))
    if x1<=x0 or y1<=y0:return None
    X,Y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1));a,b,c=q;D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
    if abs(D)<1e-9:return None
    v=((X-a[0])*(c[1]-a[1])-(c[0]-a[0])*(Y-a[1]))/D;w=((b[0]-a[0])*(Y-a[1])-(X-a[0])*(b[1]-a[1]))/D
    return X,Y,np.stack([1-v-w,v,w],-1)
def idmaps(P,O=()):
    """what is visible where; O: things that only cover (index 9999)"""
    out={}
    for n in geo.VO:
        if n in('bust','hand'):continue
        sh=geo.ART[n][1].shape;Z=np.full(sh,-1e9);I=np.full(sh,-1)
        for pi,p in list(enumerate(P))+([(9999,p) for p in O] if n=='pose' else []):
            if n=='side' and geo.base(p)=='burn' or not geo.inview(p,n) or (n!='pose' and n not in p.views and geo.base(p)=='gun'):continue
            q=geo.coords(p,n);v=np.array(p.x if n=='pose' else p.a if p.a is not None else p.v);z=-v[:,2] if n=='back' else -v[:,0] if n=='side' else v[:,2]
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
CLS=dict(head='skin',ear='skin',neck='skin',hand='skin',hair='hair',lock='hair',burn='hair',hat='felt',brim='felt',torso='shirt',sleeve='shirt',cuff='shirt',collar='shirt',poncho='wool',pelvis='cloth',leg='cloth',buckle='brass',spur='steel',gun='steel')
def reject(k,n,art,v,ink=False):
    """colours inside a part's region that belong to a neighbour"""
    B,G,R=[art[...,i] for i in range(3)];V=art.max(-1);c=CLS.get(k,'leather');rb=R-B;d=lambda m,i:nd.binary_dilation(m,iterations=i);dist=nd.distance_transform_edt(v);sc=2.4 if n=='pose' else 1
    if n=='pose':
        near=dist<3.2*geo.KV[n];bad=np.zeros(v.shape,bool) if ink else d((dist<2.6*geo.KV[n])&(V<44),2)      # painted outline along the border: the shell draws that line
        if k=='neck':bad|=dist<3*geo.KV[n]
        if k in('leg','pelvis'):return bad
        thick=lambda m:d(nd.binary_opening(m,iterations=2),2) if ink else d(m,2)      # ink lines are thin, neighbours are not
        if c=='skin':bad|=thick(near&(rb<20)&((V>50)|(not ink)))
        if k=='hand':bad|=d(((dist<6*geo.KV[n])&(V<62))|((rb<22)&(V>50)),2)
        if k=='brim':bad|=d((rb>62)&(V>80),2)
        if c=='shirt':bad|=thick(near&(((V<112)&((V>50)|(not ink)))|(rb>40)))
        if c=='wool':bad|=d(near&((V>125)|(rb>52)),2)
        if c=='felt':bad|=d(near&(rb>52)&(V>95),2)
        if c=='leather':bad|=d(near&(rb<9)&(V>50),1)
        if k=='burn':bad|=d(V>175,1)
        if c=='hair':bad|=d(near&((V>225)|(rb<20)),1)
        return bad
    bad=d((dist<6*sc)&(V<46),3 if sc>1 else 2)
    if c=='skin':bad|=d((dist<9*sc)&(rb<24),1)
    if c=='hair':bad|=d((rb<26)|(V>205),1)
    if c=='felt':bad|=d((rb>52)&(V>95),2)
    if c=='shirt':bad|=d(((V<112)&(dist<9*sc))|(rb>40),2)
    if k=='brim':bad|=d((rb>24)&(R>55),3)
    if c=='wool':bad|=d((V>150)|(rb>48),2)
    if c=='cloth':bad|=d((V>135)|((rb>33)&(R>84)),2)
    if c=='leather':bad|=d((rb<9)&(V>(62 if k in('shaft','boot','strap') else 45)),2)
    if c=='brass':bad|=rb<20
    return bad
def fill(art,e,soft=0,seed=None):
    _,(iy,ix)=nd.distance_transform_edt(~(e if seed is None or not seed.any() else seed),return_indices=True);f=art[iy,ix];f[e]=art[e]
    if soft:   # blur only what was filled in, so borders do not show nearest-pixel stitching
        k=np.clip(nd.distance_transform_edt(~e)/3,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k
    return f
def lab(im):return cv2.cvtColor(np.clip(im,0,255).astype(np.uint8)[None] if im.ndim==2 else np.clip(im,0,255).astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
def match(f,e,st):
    """turnaround art in the flat paint and palette of the pose sheet"""
    g=np.clip(f,0,255).astype(np.uint8)
    for _ in range(3):g=cv2.bilateralFilter(g,7,26,4)
    L=lab(g);a=L[e];m,s=a.mean(0),a.std(0)+1;k=np.clip(st[1]/s,.6,1.25);return cv2.cvtColor(np.clip((L-m)*k+st[0],0,255).astype(np.uint8),cv2.COLOR_LAB2BGR).astype(np.float32)
STAT={}
HOLST=cv2.fillPoly(np.zeros((1050,277),np.uint8),[np.array([(94,482),(106,482),(136,500),(152,520),(182,522),(182,560),(128,560),(124,532),(94,525)])],1)>0      # the holstered revolver of the side view; both guns are in the hands
def sources(P,O=()):
    ids=idmaps(P,O);src={};nm={p.name:i for i,p in enumerate(P)}
    for n in ('pose','front','side','back','gun'):
        im,M,EX=geo.ART[n];full=im.astype(np.float32);big=n=='pose';K=geo.KV[n]
        for pi,p in enumerate(P):
            if n not in p.views:continue
            v=(ids[n]==pi)&M
            if n=='side' and geo.base(p) in('gunbelt','gunbelt2','pelvis'):v=v&~HOLST[:v.shape[0],:v.shape[1]]
            if n=='gun':v=(ids[n]==pi)&M&(full[...,2]-full[...,0]>18)
            if not v.any():continue
            ys,xs=np.nonzero(v);y0,x0=max(ys.min()-12,0),max(xs.min()-12,0);sl=np.s_[y0:ys.max()+13,x0:xs.max()+13];art=full[sl];v=v[sl];k=geo.base(p)
            if big and p.name=='poncho':      # painted lines of the hands, guns and forearms do not belong to the cloth behind them
                oc=np.isin(ids[n],[9999]+[i for q,i in nm.items() if q[:4] in('hand','cuff')]);xs_=abs(np.arange(M.shape[1])/K+geo.VO[n][0])[None]<80;oc|=np.isin(ids[n],[nm['sleeve_L'],nm['sleeve_R']])&xs_
                v=v&~(nd.distance_transform_edt(~oc)<3.2*K)[sl]
            small=k in('round','buckle','spur','strap','hstrap','hplate','ear','collar','neck','gun')
            e=nd.binary_erosion(v,iterations=(1 if small else 2)*(2 if big else 1))&~(EX|geo.HEADEX if p.name=='head' and n=='pose' else EX)[sl]&~reject(k,n,art,v)
            if k=='gun':e=v&(nd.distance_transform_edt(v)>(3 if big else 1.5))
            elif not small:e=nd.binary_opening(e,iterations=1)
            lb,nl=nd.label(e);sz=np.bincount(lb.ravel());sz[0]=0;e=e&(sz[lb]>=.02*sz.max())
            if e.sum()<12:continue
            sd=nd.binary_erosion(e,iterations=2) if e.sum()>400 else e;sd=sd&(art.max(-1)>46) if sd.any() else e;sd=sd&(art.max(-1)>165) if p.name=='torso' and big else sd;f=fill(art,e,3,sd);c=CLS.get(k,'leather');zz=e&(art.max(-1)>40)
            if big and zz.sum()>50:STAT.setdefault(c,[]).append(lab(art)[zz])
            if n in('front','side','back') and c in('wool','shirt','cloth','leather','felt','hair') and STAT.get(c) and zz.sum()>50:q=np.concatenate(STAT[c]);f=match(f,zz,(q.mean(0),q.std(0)))
            f0=f;conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-4,0)/7).astype(np.float32);U=2 if big else 3      # upsampling keeps ink lines crisp
            f=cv2.resize(f,None,fx=U,fy=U,interpolation=cv2.INTER_CUBIC);f=np.clip(f+(f-cv2.GaussianBlur(f,(0,0),2.2))*.6,0,255)
            if big and k not in('hand','neck'):      # second copy that keeps the painted outline, for faces seen from the front
                e1=nd.binary_erosion(v,iterations=1)&~(geo.HEADEX[sl] if p.name=='head' else np.zeros(v.shape,bool))&~reject(k,n,art,v,True);g=f0.copy();g[e1]=art[e1];g=cv2.resize(g,None,fx=U,fy=U,interpolation=cv2.INTER_CUBIC);src['ink',pi]=np.clip(g+(g-cv2.GaussianBlur(g,(0,0),2.2))*.4,0,255)
            src[n,pi]=(f,K*U,(geo.VO[n][0]+x0/K,geo.VO[n][1]+y0/K),cv2.resize(conf,None,fx=U,fy=U))
    for a,i in nm.items():
        if a.endswith('_L'):
            r=nm[a[:-1]+'R']
            if ('side',r) in src:src['side',i]=src['side',r]
            if ('pose',r) in src and 'mir' in P[i].views:src['mir',i]=src['pose',r]
    for s in'LR' if 'head' in nm else '':src['side',nm['burn_'+s]]=src['side',nm['head']]      # seen from the side the sideburn is just the painted head
    return src
BASE=dict(skin=(120,150,205),leather=(38,52,78),wool=(48,56,66),shirt=(200,205,205),cloth=(44,50,52),felt=(48,56,60),steel=(130,128,126),hair=(30,60,120),brass=(80,130,160))
INNER=dict(poncho=.5,collar=.85,hair=.6)
def bake(P,TR,size,O=()):
    src=sources(P,O);nm={p.name:p for p in P};K=geo.K;tex=np.zeros((size,size,3),np.float32);done=np.zeros((size,size),bool);best=np.full((size,size),-9.)
    C={(n,i):(geo.coords(p,n)/geo.KV[n]+geo.VO[n] if n!='mir' else geo.coords(nm[p.name[:-1]+'R'],'pose')/geo.KV['pose']+geo.VO['pose']) for i,p in enumerate(P) for n in p.views if n!='mir' or p.name.endswith('_L')};off=[(a,b) for a in(-.33,0,.33) for b in(-.33,0,.33)]
    rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
    cache={}
    def side_src(n,pi,f):
        if (n,pi) not in cache:cache[n,pi]=cv2.GaussianBlur(cv2.erode(cv2.dilate(f,np.ones((9,9))),np.ones((5,5))),(0,0),7)
        return cache[n,pi]
    for pi,t,uv,N,inner in TR:
        p=P[pi];kb=geo.base(p);r=raster(np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5],(size,size))
        if r is None:continue
        X,Y,B=r;mn=B.min(-1);q=uv*size;e1,e2=q[1]-q[0],q[2]-q[0];area=abs(e1[0]*e2[1]-e1[1]*e2[0]);h=area/max(np.linalg.norm(q[(i+1)%3]-q[i]) for i in range(3))
        m=(mn>-min(1/max(h,.5),.6))&(mn>best[Y,X])
        if not m.any():continue
        b=np.clip(B[m],0,1);b/=b.sum(-1,keepdims=True);nn=b@N;nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
        if inner:nn=-nn
        tl=list(t);nb=nn[:,2]
        if p.x is not None:      # facing in the base pose, not in the A-pose
            cr=lambda V:np.cross(V[1]-V[0],V[2]-V[0]);a_=np.array(p.v)[tl];c_=cr(np.array(p.x)[tl]);c_=c_*np.sign(cr(a_)@(N.mean(0)*(1,-1,1))*(-1 if inner else 1));nb=np.full(len(b),c_[2]/(np.linalg.norm(c_)+1e-9))
            if p.a is not None:c_=cr(np.array(p.a)[tl]);c_=c_*np.sign(cr(a_)@(N.mean(0)*(1,-1,1))*(-1 if inner else 1));nn=np.repeat((c_/(np.linalg.norm(c_)+1e-9))[None],len(b),0);ws=0
        cx=np.sign(np.array(p.v)[tl][:,0].mean()) or 1;ws=nn[:,0]*cx
        if p.name[-2:] in('_L','_R'):ws=abs(ws)*np.where(ws<0,.7,1)
        W=dict(front=nn[:,2],pose=nb,mir=nb,back=-nn[:,2],side=ws,gun=np.ones(len(b)));
        if kb in('hand','gun','lock'):W['pose']=W['mir']=np.maximum(abs(nb),.5)
        if kb=='head':W['pose']=np.clip(nb-.12,0,1)*1.1*np.where((nn[:,1]>.3)&(ws>.25)&(np.array(p.x)[tl][:,1].mean()>339),.2,1)      # the beard is not smeared under the jaw
        if kb=='burn':W['pose']=(nb>.25)*1.5
        if kb in('sleeve','cuff'):W['back']=W['back']*(nb<.1)
        nbi=abs(nb) if kb=='gun' else nb;num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size]
        for n,bi in p.views.items():
            if (n,pi) not in src:continue
            f,s_,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]-np.array(o_))*s_;
            if n in('pose','mir','gun') and kb in('hand','gun','cuff','lock') and abs(nb).mean()<.55:f=side_src(n,pi,f)      # faces seen edge-on: no ink, no streaks
            if n=='side' and kb=='hplate':f=side_src(n,pi,f)
            q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);acc=0
            for o in off:acc=acc+rm(f,q+np.array(o)@J)
            if n=='pose' and ('ink',pi) in src and nbi.mean()>.2:
                ac=0;f=src['ink',pi]
                for o in off:ac=ac+rm(f,q+np.array(o)@J)
                k_=np.clip((nbi[:,None]-.2)/.25,0,1);acc=acc*(1-k_)+ac*k_
            w=(np.clip(W[n],0,1)*bi)**7*(rm(cf,q)**2+1e-3)+1e-9*(bi+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=BASE[CLS.get(kb,'leather')];den[:]=1
        c=num/den[:,None]
        if kb=='gun' and not p.name.startswith('gun_grip'):g=c.mean(1,keepdims=True);c=g+(c-g)*.5
        if kb=='holster' and np.array(p.v)[list(t)][:,1].max()<672 and min(t)>=48:c=c*0+np.array((22,30,44.))                       # empty inside
        tex[Y[m],X[m]]=c*(INNER.get(kb,1) if inner else 1);best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
