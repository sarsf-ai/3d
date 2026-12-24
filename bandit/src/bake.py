"""projects the sheet art onto the mesh texture. worker: python3 bake.py job.pkl out.npy"""
import cv2,numpy as np,geo
from scipy import ndimage as nd
K=geo.K;S=geo.S
def tris(f):return [f] if len(f)==3 else [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]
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
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else -v[:,0]+(1000 if p.name[:3] in('arm','sle','bra') else 0)
            if n=='side' and p.name[:3]=='bra':z=z+100
            if n=='side' and p.name[:3]=='sle':z=z+50
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
def reject(name,n,art,v):
    """colours inside a part's region that belong to a neighbour. Cloth here is nearly as dark as the ink, so classes are by hue"""
    B,G,R=[art[...,i] for i in range(3)];V=art.max(-1);k=name.split('_')[0];d=lambda m,i:nd.binary_dilation(m,iterations=i)
    red=(R-G>42)&(R-B>32)&(G<100);skin=(R>125)&(R-B>42)&(G>78)&(R-G<75)&(n=='side' or k in('head','turban','neck','sleeve','bracer'));brown=(R-B>17)&~red&~skin;gold=(R-B>52)&(R-G<48)&(V>105)
    edge=nd.distance_transform_edt(v)<(7 if k not in('brooch','knot','panel') else 4);ink=edge&(V<30);bad=np.zeros(V.shape,bool)
    if k=='head':bad=d(nd.binary_opening(red,iterations=3),4)          # scarf, not the lips
    if k=='turban':bad=d(red|skin|brown,3)
    if k=='neck':bad=d(red|skin,2)
    if k in('scarf','tail'):bad=~d((R-G>28)&(V>55),1)|d(gold|(brown&(R-G<30)&(V>70)),2)
    if k in('torso','panel'):bad=d(red|skin,3)|(edge&(V<34))
    if k in('sleeve','bracer','wrap'):bad=d(red|skin|((R-B>22)&(V>55)),2)
    if k=='leg':bad=d(red|skin|((R-B>18)&(V>48)),2)
    if k=='arm':bad=~((R-B>32)&(V>85))
    if k in('pad','baldric','belt','knot','pouch'):bad=d(red|(skin if k!='pouch' else red),2)|(edge&(R-B<14))
    if k in('pad','baldric','belt'):bad|=d((R-B<11)&(V>34),1)
    if k=='fold':bad=d(edge&(R-B<9),1)
    if k=='coat':bad=d(red|skin,3)|(edge&(V<34))
    if k=='under':bad=d((R-B>14)&(V>45),2)
    if k=='brooch':bad=R-B<25
    return bad|ink
def seeds(name,n,art,e):
    """pixels allowed to spread into hidden areas: no ink along the border, and no trim colour on the vest"""
    V=art.max(-1);k=name.split('_')[0];t={'scarf':85,'tail':85,'brooch':60,'pad':75,'baldric':75,'knot':75,'belt':70,'pouch':75,'fold':58,'boot':48,'arm':120,'head':34}.get(k,37);s=e.copy()
    for _ in range(1 if k in('under','coat','panel','brooch','turban','wrap','bracer') else 3):s&=~((nd.distance_transform_edt(s)<3)&(V<t))
    e=s
    if k in('torso','sleeve','bracer','wrap','leg'):s=s&(art[...,2]-art[...,0]<13)
    return e,(nd.binary_erosion(s) if s.sum()>400 else s)
def fill(art,e,soft=0,seed=None):
    _,(iy,ix)=nd.distance_transform_edt(~(e if seed is None or not seed.any() else seed),return_indices=True);f=art[iy,ix];f[e]=art[e]
    if soft:   # blur only what was filled in, so borders do not show nearest-pixel stitching
        k=np.clip(nd.distance_transform_edt(~e)/3,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k
    return f
def shade(art,n):
    """shadow the turban throws on the face: hard-edged facets, near black over the eyes so they cannot be seen, lighter towards the jaw"""
    h,w=art.shape[:2];yy,xx=np.mgrid[:h,:w];x=xx/K+geo.VO[n][0];y=yy/K+geo.VO[n][1]
    u=np.abs(x-geo.CX) if n=='front' else np.clip((1086-x)*1.05,0,60)
    B,G,R=[art[...,i] for i in range(3)]
    face=(y>286)&(y<384)&((u<np.interp(y,[286,318,335,350,365,382],[41,40,37,31,24,6])) if n=='front' else (x>np.interp(y,[286,330,350,378],[1050.5,1051,1056,1066])))
    if n=='back':return art
    e1=np.interp(u,[0,7,12,26,40],[325,321,317,322,329]);e2=np.interp(u,[0,9,16,30,40],[341,336,333,342,350])
    out=art.copy();tint=np.array((.86,.80,.84))                         # cool the skin a little as it darkens
    a=face&(y<e1);b=face&(y>=e1)&(y<e2);c=face&(y>=e2)
    for m,v in((c,art*.62*tint),(b,art*.36*tint),(a,np.zeros_like(art)+np.array((20,19,24)))):
        q=cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)[...,None];q[~face]=0;out=out*(1-q)+v*q
    return out.astype(np.float32)
def sources(P):
    ids=idmaps(P);src={};nm={p.name:i for i,p in enumerate(P)}
    for n in geo.VO:
        full=cv2.imread(S+n+'.png',-1)[...,:3].astype(np.float32)
        for pi,p in enumerate(P):
            v=(ids[n]==pi)&geo.MASK[n]
            if not v.any():continue
            ys,xs=np.nonzero(v);y0,x0=max(ys.min()-12,0),max(xs.min()-12,0);sl=np.s_[y0:ys.max()+13,x0:xs.max()+13];art=full[sl];v=v[sl];lit=art
            if p.name=='head':art=shade(full,n)[sl]
            small=p.name in('brooch','knot','panel','neck') or p.name[:3]=='arm'
            e=nd.binary_erosion(v,iterations=1 if small else 2)&~reject(p.name,n,lit,v);e=e if small else nd.binary_opening(e,iterations=1)
            lb,nl=nd.label(e);sz=np.bincount(lb.ravel());sz[0]=0;e=e&(sz[lb]>=.02*sz.max())
            if e.sum()<15:continue
            e0=e;e,sd=seeds(p.name,n,lit,e)
            if e.sum()<15:e,sd=e0,e0
            conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-4,0)/7).astype(np.float32);U=3;f=fill(art,e,3,sd)      # 3x upsample keeps ink lines crisp
            f=cv2.resize(f,None,fx=U,fy=U,interpolation=cv2.INTER_CUBIC);f=np.clip(f+(f-cv2.GaussianBlur(f,(0,0),2.2))*.6,0,255)
            src[n,pi]=(f,K*U,(geo.VO[n][0]+x0/K-(U-1)/2/U/K*0,geo.VO[n][1]+y0/K),cv2.resize(conf,None,fx=U,fy=U))
    for a,i in nm.items():
        if a.endswith('_L') and ('side',nm[a[:-1]+'R']) in src:src['side',i]=src['side',nm[a[:-1]+'R']]
    return src
def bake(P,TR,size):
    src=sources(P);tex=np.zeros((size,size,3),np.float32);done=np.zeros((size,size),bool);best=np.full((size,size),-9.)
    C={(n,i):geo.coords(p,n) for n in geo.VO for i,p in enumerate(P)};off=[(a,b) for a in(-.33,0,.33) for b in(-.33,0,.33)]
    for pi,t,uv,N in TR:
        p=P[pi];r=raster(np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5],(size,size))
        if r is None:continue
        X,Y,B=r;mn=B.min(-1);q=uv*size;e1,e2=q[1]-q[0],q[2]-q[0];area=abs(e1[0]*e2[1]-e1[1]*e2[0]);h=area/max(np.linalg.norm(q[(i+1)%3]-q[i]) for i in range(3))
        m=(mn>-min(1/max(h,.5),.6))&(mn>best[Y,X])
        if not m.any():continue
        b=np.clip(B[m],0,1);b/=b.sum(-1,keepdims=True);nn=b@N;nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
        cx=np.sign(np.array(p.v)[list(t)][:,0].mean()) or 1;sg=cx if p.name[-2:] not in('_L','_R') or p.name[:3] in('leg','boo','fol','wra','und') else (1 if p.name.endswith('_L') else -1)
        ws=nn@np.array((p.side[0]*sg,p.side[1],0.))
        if p.name[-2:] in('_L','_R'):ws=abs(ws)*np.where(ws<0,.7,1)
        W={'front':nn[:,2],'back':-nn[:,2],'side':ws};num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size]
        for vi,n in enumerate(('front','side','back')):
            if (n,pi) not in src or p.bias[vi]==0:continue
            f,s_,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]/K+geo.VO[n]-np.array(o_))*s_;q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);acc=0
            rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
            for o in off:acc=acc+rm(f,q+np.array(o)@J)
            w=(np.clip(W[n],0,1)*p.bias[vi])**7*(rm(cf,q)**2+1e-3)+1e-9*(p.bias[vi]+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=(30,29,32);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None];best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
def flat(P):
    """one colour per triangle, median of the art under it, for the ~170 tri version"""
    ids=idmaps(P);A={n:cv2.imread(S+n+'.png',-1)[...,:3].astype(float) for n in geo.VO};out=[]
    for p in P:
        for f in p.f:
            for t in tris(f):
                v=np.array(p.v)[list(t)];N=np.cross(v[1]-v[0],v[2]-v[0]);N/=np.linalg.norm(N)+1e-9;k=sorted((-abs(N[2])*1.05,-abs(N[0])));n=('front' if v[:,2].mean()>0 or p.name=='panel' else 'back') if abs(N[2])>.45 else 'side'
                if p.name[:3]=='arm':n='front' if v[:,2].mean()>-20 else 'back'
                q=(p.mirror('m') if 0 else p);r=raster(geo.coords(q,n)[list(t)],geo.MASK[n].shape);col=None
                if r is not None:
                    X,Y,B=r;m=(B>.04).all(-1)&geo.MASK[n][Y,X];c=A[n][Y[m],X[m]]
                    if p.name in('head','turban','leg_L','leg_R','torso','coat'):q=c[c[:,2]-c[:,0]<16];c=q if len(q)>3 else c          # cloth only, no scarf red or leather
                    if p.name=='scarf':c=c[c[:,2]-c[:,1]>45]
                    if p.name[:3]=='pad':c=c[c[:,2]-c[:,0]>25]
                    if len(c)>3:c=c[c.max(1)>32] if (c.max(1)>32).sum()>3 else c;col=c[np.argsort(c.sum(1))[len(c)//2]]
                out.append(col if col is not None else out[-1])
    return out
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
