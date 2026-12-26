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
INKED=('rope','knots','fangs','teeth','teethlow');NOFUR=INKED+('nose','fern')
SOLID=dict(rope=(58,88,124),knots=(72,108,146),fangs=(196,224,238),fern=(56,130,102),maw=(52,44,84),tongue=(96,84,150),teeth=(205,232,242),teethlow=(205,232,242),foreclaw_R=(74,66,62),foreclaw_L=(74,66,62),hindclaw_R=(74,66,62),hindclaw_L=(74,66,62))      # BGR
SMALL=('ear_R','ear_L','jaw','nose','rope','knots','fangs','fern','ruff')
def white(art):
    """the sheet's grey-green wolf in white fur: moss, fern, eyes and ink keep their colours"""
    h=cv2.cvtColor(np.clip(art,0,255).astype(np.uint8),cv2.COLOR_BGR2HSV).astype(np.float32);H,S_,V=h[...,0],h[...,1],h[...,2]
    r=lambda v,a,b:np.clip((v-a)/(b-a),0,1)
    moss=cv2.GaussianBlur((r(H,24,29)*r(75,H-1,H+4)*r(S_,72,100)*r(V,40,55)).astype(np.float32),(0,0),.7);ink=1-r(V,30,48)
    t=np.interp(V,[40,60,90,125,170,215],[0,.26,.57,.8,.94,1.])[...,None];f=np.array((170,155,147.))*(1-t)+np.array((250,251,252.))*t
    f=f*(1-r(S_,45,95)*r(26,H,H+4))[...,None]+f*np.array((.93,.975,1.))*(r(S_,45,95)*r(26,H,H+4))[...,None]      # the tan parts stay a touch warmer
    k=np.maximum(moss,ink)[...,None];return (art*np.where(moss[...,None]>ink[...,None],1.08,1.)*k+f*(1-k)).clip(0,255).astype(np.float32)
def idmaps(P):
    out={}
    for n in geo.VO:
        sh=geo.MASK[n].shape;Z=np.full(sh,-1e9);I=np.full(sh,-1)
        for pi,p in enumerate(P):
            if not geo.inview(p,n):continue
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else v[:,0]*(1 if n=='sideL' else -1)
            z=z+(300 if p.name in('rope','knots','fangs') and n!='front' else 40 if p.name=='ruff' else 60 if p.name[:3]=='ear' and n!='front' else 0)
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
def fill(art,e,soft=0,seed=None):
    _,(iy,ix)=nd.distance_transform_edt(~(e if seed is None or not seed.any() else seed),return_indices=True);f=art[iy,ix];f[e]=art[e]
    if soft:   # blur only what was filled in, so borders do not show nearest-pixel stitching
        k=np.clip(nd.distance_transform_edt(~e)/3,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k
    return f
def sources(P):
    ids=idmaps(P);src={};nm={p.name:i for i,p in enumerate(P)};neck=[nm[k] for k in('rope','knots','fangs')]
    for n in geo.VO:
        full=cv2.imread(geo.FILE(n),-1)[...,:3].astype(np.float32);wh=white(full);over=nd.binary_dilation(np.isin(ids[n],neck),iterations=5);h=cv2.cvtColor(full.astype(np.uint8),cv2.COLOR_BGR2HSV).astype(int);oy=geo.VO[n][1];Y_=np.mgrid[:full.shape[0],:full.shape[1]][0]/K+oy
        for pi,p in enumerate(P):
            if p.name in SOLID or not geo.inview(p,n):continue
            v=((ids[n]==pi)|((ids[n]==nm['ruff']) if p.name=='body' else False))&geo.MASK[n]
            if not v.any():continue
            small=p.name in SMALL;e=nd.binary_erosion(v,iterations=1 if small else 2);dt=nd.distance_transform_edt(v);V=full.max(-1);fur=p.name not in NOFUR
            if fur:e&=~over&~((dt<(5 if small else 9))&(V<(62 if small else 76)))
            if n=='back' and p.name in('body','tail'):e&=~((dt<9)&(V<40))
            if p.name=='nose':e&=~nd.binary_dilation(full[...,2]-full[...,0]>22,iterations=2)
            if p.name=='head' and n=='front':e&=Y_<590
            if p.name=='body' and n=='front':e&=Y_>618      # the chin is drawn lower there
            if e.sum()<15:continue
            lb,nl=nd.label(e);sz=np.bincount(lb.ravel());sz[0]=0;e=e&(sz[lb]>=(.004 if small else .02)*sz.max());ys,xs=np.nonzero(e);y0,x0=max(ys.min()-12,0),max(xs.min()-12,0);sl=np.s_[y0:ys.max()+13,x0:xs.max()+13];e=e[sl];art=(wh if fur else full)[sl]
            s=e.copy()
            if fur:s&=~((nd.distance_transform_edt(s)<4)&(V[sl]<60))
            conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-4,0)/7).astype(np.float32);U=3;f=fill(art,e,3,s if s.sum()>20 else e)
            f=cv2.resize(f,None,fx=U,fy=U,interpolation=cv2.INTER_CUBIC);f=np.clip(f+(f-cv2.GaussianBlur(f,(0,0),2.2))*.6,0,255)
            src[n,pi]=(f,K*U,(geo.VO[n][0]+x0/K,oy+y0/K),cv2.resize(conf,None,fx=U,fy=U))
    for s in 'RL':      # toes and heels no drawing shows: hind paws take the front paws' toes, and the other way round
        src['front',nm['hindpaw_'+s]]=src['front',nm['forepaw_'+s]];src['back',nm['forepaw_'+s]]=src['back',nm['hindpaw_'+s]]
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
        if p.name in SOLID:sh_=(.8+.28*nn@np.array((-.3,.75,.5)))[:,None];tex[Y[m],X[m]]=np.array(SOLID[p.name])*np.clip(sh_,.55,1.15);best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1;continue
        wr,wl=-nn[:,0],nn[:,0]
        if p.name[-2:]=='_R' or p.name=='fern':wr=abs(wr)      # inner sides borrow the outer drawing
        if p.name[-2:]=='_L':wl=abs(wl)
        nz=nn[:,2];wf,wb=nz,-nz
        if p.name[:7]=='foreleg':wf=abs(nz)
        if p.name[:7]=='hindleg':wb=abs(nz)
        BI=dict(front=p.bias[0],side=p.bias[1],sideL=p.bias[1],back=p.bias[2] or .3)
        W={'front':wf,'back':wb,'side':wr,'sideL':wl};num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size]
        for n in geo.VO:
            if (n,pi) not in src:continue
            f,s_,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]/K+geo.VO[n]-np.array(o_))*s_;q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);acc=0
            rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
            for o in off:acc=acc+rm(f,q+np.array(o)@J)
            w=(np.clip(W[n],0,1)*BI[n])**7*(rm(cf,q)**2+1e-3)+1e-9*(BI[n]+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=(70,86,98);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None];best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
