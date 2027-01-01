"""projects the sheet art onto the mesh texture. worker: python3 bake.py job.pkl out.npy"""
import cv2,numpy as np,geo
from geo import tris
from scipy import ndimage as nd
K=geo.K
def raster(q,shape):
    x0,y0=np.maximum(np.floor(q.min(0)).astype(int)-1,0);x1,y1=np.minimum(np.ceil(q.max(0)).astype(int)+2,(shape[1],shape[0]))
    if x1<=x0 or y1<=y0:return None
    X,Y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1));a,b,c=q;D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
    if abs(D)<1e-9:return None
    v=((X-a[0])*(c[1]-a[1])-(c[0]-a[0])*(Y-a[1]))/D;w=((b[0]-a[0])*(Y-a[1])-(X-a[0])*(b[1]-a[1]))/D
    return X,Y,np.stack([1-v-w,v,w],-1)
def idmaps(P):
    out={}
    for n in geo.VO:
        sh=geo.MASK[n].shape;Z=np.full(sh,-1e9);I=np.full(sh,-1)
        for pi,p in enumerate(P):
            if not geo.inview(p,n):continue
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else -v[:,0]
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;m=(B>-1e-6).all(-1);zz=B@z[list(t)];m&=zz>Z[Y,X];Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
CLS=dict(hand='skin',strap='leather',belt='leather',sling='leather',wrap='leather',boot='leather',pad='leather',pouch='leather',case='leather',flask='leather',sash='purple',tail='purple',bracer='any',plate='any',spaulder='any',lame='any',jambiya='any',scabbard='any',guard='any',dagger='any',hidden='any',buckle='any',void='any')
yy,xx=np.mgrid[:geo.MASK['side'].shape[0],:geo.MASK['side'].shape[1]];X_=xx/K+geo.VO['side'][0];Y_=yy/K+geo.VO['side'][1]
SIDEARM=(((X_-684)/38)**2+((Y_-284)/40)**2<1)|((X_>690)&(X_<731)&(Y_>284)&(Y_<310))      # the foreshortened arm of the side drawing
_j=np.zeros(X_.shape,np.uint8);cv2.fillPoly(_j,[np.int32((np.array([(750,345),(731,349),(736,372),(720,384),(714,410),(694,434),(664,448),(668,455),(694,456),(718,446),(738,415),(750,385)])-geo.VO['side'])*K)],1);SIDEKNIFE=_j>0      # his right-hip jambiya must not be mirrored to the left
def reject(k,n,art,v,ink):
    """colours inside a part's region that belong to a neighbour; ink=True keeps the painted outline"""
    B,G,R=[art[...,i] for i in range(3)];V=art.max(-1);c=CLS.get(k,'cloth');dist=nd.distance_transform_edt(v);d=lambda m,i=2:nd.binary_dilation(nd.binary_opening(m,iterations=1),iterations=i);near=dist<4.5*K
    bad=np.zeros(v.shape,bool) if ink else nd.binary_dilation((dist<2.6*K)&(V<(44 if c in('leather','skin','any') else 36)),iterations=2)
    skin=(R>130)&(R-B>28);brown=(R-B>12)&(V>48)&~skin;purple=(B-G>26)&(V>70)
    if c!='skin':bad|=d(skin&near)
    if c in('cloth','purple'):bad|=d(brown&near)
    if c=='cloth' and k not in('hood','coat','cape'):bad|=d(purple&(dist<3*K))
    if c=='leather':bad|=d((R-B<4)&(V>52)&near)
    if k=='cape':bad|=d((V>112)&(R-G>-20),3)
    if k=='jambiya':bad|=d((V>205)&(R>150),2)
    if k in('guard','scabbard'):bad|=d(V>165,1)
    if c=='skin':bad|=d((R-B<20)&(V>50)&near,1)
    return bad
def fill(art,e,soft=0,seed=None):
    _,(iy,ix)=nd.distance_transform_edt(~(e if seed is None or not seed.any() else seed),return_indices=True);f=art[iy,ix];f[e]=art[e]
    if soft:k=np.clip(nd.distance_transform_edt(~e)/6,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k      # blur only what was filled in
    return f
def sources(P,masks=None):
    ids=idmaps(P);src={};nm={p.name:i for i,p in enumerate(P)}
    for n in geo.VO:
        full=geo.ART[n][...,:3].astype(np.float32);full=np.clip(full+(full-cv2.GaussianBlur(full,(0,0),2.4))*.7,0,255)
        for pi,p in enumerate(P):
            if p.views[n]<=0:continue
            v=(ids[n]==pi)&geo.MASK[n]
            if n=='side':v&=~(SIDEARM|SIDEKNIFE)
            if n=='side' and geo.base(p)=='coat':v&=Y_>430      # the painted hip belts
            if not v.any():continue
            ys,xs=np.nonzero(v);y0,x0=max(ys.min()-20,0),max(xs.min()-20,0);sl=np.s_[y0:ys.max()+21,x0:xs.max()+21];art=full[sl];v=v[sl];k=geo.base(p)
            small=k in('hand','buckle','guard','strap','flask','case','dagger','hidden','jambiya','lame','tail')
            def part(ink):
                e=nd.binary_erosion(v,iterations=1 if ink else 2 if small else 4)&~reject(k,n,art,v,ink);lb,_=nd.label(e);sz=np.bincount(lb.ravel());sz[0]=0;return e&(sz[lb]>=.015*max(sz.max(),1))
            e=part(False)
            if e.sum()<40:e=nd.binary_erosion(v,iterations=1)
            if e.sum()<10:continue
            sd=nd.binary_erosion(e,iterations=3);sd=sd if sd.sum()>60 else e;f=fill(art,e,7,sd);conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-8,0)/16).astype(np.float32);g=f.copy();e1=part(True);g[e1]=art[e1]
            if masks is not None:masks[n,pi]=(e,e1)
            src[n,pi]=(f,g,(geo.VO[n][0]+x0/K,geo.VO[n][1]+y0/K),conf)
    for a,i in nm.items():
        if a.endswith('_L') and ('side',nm.get(a[:-1]+'R',-1)) in src:src['side',i]=src['side',nm[a[:-1]+'R']]
    return src
INNER=dict(hood=.1,coat=.45,cape=.8)
def bake(P,TR,size):
    src=sources(P);tex=np.zeros((size,size,3),np.float32);done=np.zeros((size,size),bool);best=np.full((size,size),-9.);off=[(a,b) for a in(-.33,0,.33) for b in(-.33,0,.33)];cache={}
    C={(n,i):geo.coords(p,n)/K+geo.VO[n] for n in geo.VO for i,p in enumerate(P)}
    rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
    def smooth(n,pi,f):
        if (n,pi) not in cache:cache[n,pi]=cv2.GaussianBlur(cv2.erode(cv2.dilate(f,np.ones((9,9))),np.ones((5,5))),(0,0),8)
        return cache[n,pi]
    for pi,t,uv,N,inner in TR:
        p=P[pi];k=geo.base(p);r=raster(np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5],(size,size))
        if r is None:continue
        X,Y,B=r;mn=B.min(-1);q=uv*size;e1,e2=q[1]-q[0],q[2]-q[0];area=abs(e1[0]*e2[1]-e1[1]*e2[0]);h=area/max(np.linalg.norm(q[(i+1)%3]-q[i]) for i in range(3))
        m=(mn>-min(1/max(h,.5),.6))&(mn>best[Y,X])
        if not m.any():continue
        b=np.clip(B[m],0,1);b/=b.sum(-1,keepdims=True);nn=b@N;nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
        if inner and k=='coat':nn=-nn
        cx=np.sign(np.array(p.v)[list(t)][:,0].mean()) or 1;ws=nn[:,0]*cx
        if p.name[-2:] in('_L','_R'):ws=abs(ws)*np.where(ws<0,.7,1)
        W=dict(front=nn[:,2],back=-nn[:,2],side=ws);num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size];nf=np.array(N).mean(0);nf/=np.linalg.norm(nf)+1e-9
        flat=max(abs(nf[2]),abs(nf[0]) if p.views['side'] else 0)<(.3 if k in geo.ARM else .42)      # faces no drawing looks at: no ink, no streaks
        for n,bi in p.views.items():
            if (n,pi) not in src or bi<=0:continue
            f,g,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]-np.array(o_))*K
            if k in('pouch','case') and abs(nf[0])>.7 and n=='front':A_=np.array(p.v);z=A_[:,2];Q3[:,0]=((A_[:,0].min()+(z[list(t)]-z.min())/np.ptp(z)*np.ptp(A_[:,0]))+geo.CX-o_[0])*K;W=dict(front=np.ones(len(b)),back=W['back']*0,side=ws*0)
            q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);a=f=smooth(n,pi,f) if flat else f;acc=sum(rm(f,q+np.array(o)@J) for o in off)
            s_=np.clip((W[n][:,None]-.25)/.25,0,1)
            if not flat and s_.max()>0:acc=acc*(1-s_)+sum(rm(g,q+np.array(o)@J) for o in off)*s_
            w=(np.clip(W[n],0,1)*bi)**7*(rm(cf,q)**2+1e-3)+1e-9*(bi+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=(38,32,34);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None]*(INNER.get(k,1) if inner else 1);best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
def flat(P):
    """one colour per triangle (median of the art under it) for the ~270 tri version"""
    ids=idmaps(P);out=[]
    for pi,p in enumerate(P):
        k=geo.base(p);c0=CLS.get(k,'cloth')
        for f in p.f:
            for t in tris(f):
                v=np.array(p.v)[list(t)];N=np.cross(v[1]-v[0],v[2]-v[0]);N/=np.linalg.norm(N)+1e-9;arm=k in geo.ARM+('spaulder','lame','pad','hidden')
                n='side' if abs(N[0])>.72 and not arm else 'front' if v[:,2].mean()>(-12 if k=='hand' else 0) or k=='void' else 'back'
                if k in('scabbard','cape'):n='back'
                q=p if n!='side' or p.name[-2:]!='_L' else P[[z.name for z in P].index(p.name[:-1]+'R')];tt=list(t);r=raster(geo.coords(q,n)[tt],geo.MASK[n].shape);col=None
                if r is not None:
                    X,Y,B=r;m=(B>.04).all(-1)&geo.MASK[n][Y,X]
                    if n=='side':m&=~SIDEARM[Y,X]
                    c=geo.ART[n][Y[m],X[m],:3].astype(float)
                    if len(c):
                        br=(c[:,2]-c[:,0]>12)&(c.max(1)>48);sk=(c[:,2]>130)&(c[:,2]-c[:,0]>28);pu=(c[:,0]-c[:,1]>26)&(c.max(1)>70);g=dict(leather=br&~sk,skin=sk,purple=~br&~sk,cloth=~br&~sk&~pu).get(c0,np.ones(len(c),bool))&((c.max(1)>42)|(k=='void'));c=c[g] if g.sum()>8 else c[:0]
                    if len(c):col=c[np.argsort(c.sum(1))[int(len(c)*.55)]]
                out.append(np.array((30,25,27.)) if k=='pelvis' else np.array((8,6,7.)) if k=='void' else np.clip(col*{'coat':1.25,'leg':.85,'jambiya':1.3,'scabbard':1.15}.get(k,1),0,255) if col is not None else out[-1])
    return out
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
