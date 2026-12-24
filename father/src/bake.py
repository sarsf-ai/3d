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
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else -v[:,0]+(1000 if p.name[:3] in('arm','sle','cuf') else 0)
            if n=='side' and p.name[:3]=='cuf':z=z+100
            if n=='side' and p.name[:3]=='sle':z=z+50
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
def reject(name,n,art,v):
    """colours inside a part's region that belong to a neighbour"""
    B,G,R=[art[...,i] for i in range(3)];V=art.max(-1);sat=V-art.min(-1);H,W=V.shape
    Y=np.arange(H)[:,None]/K+geo.VO[n][1]+0*V;X=np.arange(W)[None]/K+geo.VO[n][0]+0*V;k=name.split('_')[0]
    skin=(R-B>52)&(V>165)&(R-G>25);cream=(V>135)&(sat<48);brown=(R-B>30)&(V<165);gold=(R-B>62)&(G-B>38)&(V>105)&(R-G<48)
    edge=nd.distance_transform_edt(v)<(9 if k not in('ear','keys','bow','collar','neck') else 5);ink=edge&(V<60)      # outline ink only counts as dirt next to the part's border
    bad=np.zeros(V.shape,bool);d=lambda m,i:nd.binary_dilation(m,iterations=i)
    if k in('sleeve','cuff','collar'):bad=(edge&(V<112))|d(V<88,2)|d(brown&(sat>45),1)|(d(skin,1) if k!='sleeve' else skin)
    if k in('arm','ear','neck'):bad=(edge&(V<112))|((V<108)&(k!='arm'))|cream|((B>G) if k!='arm' else False)
    if k=='head':bad=(n=='back')&((R-B>38)|cream)&(Y>300)|(n=='side')&(X<1003)&(Y>300)&(skin|cream)|(V<45)&(n!='front')&(Y<215)
    if k=='torso':bad=(skin&(n!='front'))|((V>120)&(sat<60)&((n=='back')|((n=='side')&((X<1036)|(Y>405)))|((n=='front')&((abs(X-geo.CX)>62)))))|((n=='side')&(Y>495)&(X<1012)&(R-B>24));bad=d(bad,2);bad|=(V<62)&d(bad,9)
    if k in('leg','pelvis'):bad=cream|d(skin|((R-B>32)&(V>135)),3)|(d((R-B>36)&(R-G>14),2) if k=='leg' else False)
    if k in('belt',):bad=d(skin,3)|cream|d(gold,3)|((n=='side')&(X>975)&(X<1030))
    if k in('apron',):bad=d(gold,4)|d(cream,3)|skin|((n=='front')&(X>438)&(X<486)&(Y>583)&(Y<681))|((n=='side')&(X>1040)&(X<1078)&(Y>583)&(Y<681))|((n=='side')&(sat<28)&(X<1026))
    if k=='towel':bad=(edge&(V<110))|d(V<85,2)|d(skin,3)|(sat>75)
    if k=='pouch':bad=ink
    if k in('fold','boot'):bad=ink
    if k=='lining':bad=(R-B<18)|(V<34)
    if k=='bow':bad=(R-B<30)|(V<60)
    if k=='keys':bad=~gold
    return bad|(ink if k!='keys' else False)
def fill(art,e,soft=0):
    _,(iy,ix)=nd.distance_transform_edt(~e,return_indices=True);f=art[iy,ix]
    if soft:   # blur only what was filled in, so borders do not show nearest-pixel stitching
        k=np.clip(nd.distance_transform_edt(~e)/3,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k
    return f
def headhi(valid):
    """the sheet's big head drawing, registered onto the front view: 6 px per sheet unit"""
    im=cv2.imread(S+'front.png',-1)[...,:3];hd=cv2.imread(S+'head.png',-1);d=hd[...,:3];Q=6;x0,y0,x1,y1=462,200,576,364
    f=im[int((y0-195)*K):int((y1-195)*K),int((x0-190)*K):int((x1-190)*K)];g=lambda x:cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(0,0),2).astype(np.float32)
    fx,fy=int((x0-190)*K)/K+190,int((y0-195)*K)/K+195;s=1.44;W=np.float32([[s,0,(289.8-205)*K-s*(CXF-fx)*K],[0,s,(203.7-85)*K-s*(282-fy)*K]])
    cc,W=cv2.findTransformECC(g(f),g(d),W,cv2.MOTION_AFFINE,(3,400,1e-6),None,5);print('head registration %.3f'%cc)
    M=np.vstack([W,[0,0,1]])@np.array([[K/Q,0,(x0-fx)*K],[0,K/Q,(y0-fy)*K],[0,0,1]]);sz=((x1-x0)*Q,(y1-y0)*Q)
    o=cv2.warpAffine(d,M[:2],sz,flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).astype(np.float32);m=cv2.warpAffine(hd[...,3],M[:2],sz,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    A=np.float32([[K/Q,0,(x0-190)*K],[0,K/Q,(y0-195)*K]]);v=cv2.warpAffine(valid.astype(np.uint8),A,sz,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    e=nd.binary_erosion(m&v,iterations=13);cv2.imwrite(geo.WORK+'headhi.png',np.where(e[...,None],o,(255,0,255)).astype(np.uint8));return fill(o,e,8),Q,(x0,y0)
CXF=geo.CX
def sources(P):
    ids=idmaps(P);src={};nm={p.name:i for i,p in enumerate(P)}
    for n in geo.VO:
        art=cv2.imread(S+n+'.png',-1)[...,:3].astype(np.float32)
        for pi,p in enumerate(P):
            v=(ids[n]==pi)&geo.MASK[n];small=p.name[:3] in('ear','key','bow','col','lin') or p.name=='neck'
            if not v.any():continue
            e=nd.binary_erosion(v,iterations=2 if p.name=='bow' else 1 if small else 3)&~reject(p.name,n,art,v);e=e if small else nd.binary_opening(e,iterations=1)
            if e.sum()<15:continue
            conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-4,0)/7).astype(np.float32);src[n,pi]=(fill(art,e,4),K,geo.VO[n],conf)
            if p.name=='head' and n=='front':
                q,s,o=headhi(v);src[n,pi]=(q,s,o,np.ones(q.shape[:2],np.float32))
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
        cx=np.sign(np.array(p.v)[list(t)][:,0].mean()) or 1;sg=cx if p.name[-2:] not in('_L','_R') or p.name[:3] in('leg','boo','fol') else (1 if p.name.endswith('_L') else -1)
        ws=nn@np.array((p.side[0]*sg,p.side[1],0.))
        if p.name[-2:] in('_L','_R'):ws=abs(ws)*np.where(ws<0,.7,1)
        W={'front':nn[:,2],'back':-nn[:,2],'side':ws};num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size]
        for vi,n in enumerate(('front','side','back')):
            if (n,pi) not in src or p.bias[vi]==0:continue
            f,s_,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]/K+geo.VO[n]-np.array(o_))*s_;q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);acc=0
            rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
            for o in off:acc=acc+rm(f,q+np.array(o)@J)
            w=(np.clip(W[n],0,1)*p.bias[vi])**7*(rm(cf,q)**2+1e-3)+1e-9*(p.bias[vi]+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=(40,52,70);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None];best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
def flat(P):
    """one colour per triangle, median of the art under it, for the ~120 tri version"""
    ids=idmaps(P);A={n:cv2.imread(S+n+'.png',-1)[...,:3].astype(float) for n in geo.VO};out=[]
    for p in P:
        for f in p.f:
            for t in tris(f):
                v=np.array(p.v)[list(t)];N=np.cross(v[1]-v[0],v[2]-v[0]);N/=np.linalg.norm(N)+1e-9;k=sorted((-abs(N[2])*1.05,-abs(N[0])));n=('front' if v[:,2].mean()>0 or p.name=='apron' else 'back') if abs(N[2])>.45 else 'side'
                if p.name[:3]=='arm':n='front' if v[:,2].mean()>-14 else 'back'
                q=(p.mirror('m') if n=='side' and p.name.endswith('_L') else p);r=raster(geo.coords(q,n)[list(t)],geo.MASK[n].shape);col=None
                if r is not None:
                    X,Y,B=r;m=(B>.04).all(-1)&geo.MASK[n][Y,X];c=A[n][Y[m],X[m]]
                    if p.name[:3]=='leg' and v[:,1].mean()<890:c=c[c[:,2]-c[:,0]<30]
                    if len(c)>3:c=c[c.max(1)>45] if (c.max(1)>45).sum()>3 else c;col=np.median(c,0)
                out.append(col if col is not None else out[-1])
    return out
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
