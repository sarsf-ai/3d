import cv2,numpy as np,geo,face as FC
from scipy import ndimage as nd
K=geo.K;S=geo.S;SS=2
def tris(f): return [f] if len(f)==3 else [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]
def raster(q,shape):
    """yield pixel idx + barycentric for one 2D triangle"""
    x0,y0=np.maximum(np.floor(q.min(0)).astype(int),0);x1,y1=np.minimum(np.ceil(q.max(0)).astype(int)+1,(shape[1],shape[0]))
    if x1<=x0 or y1<=y0:return None
    X,Y=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1));a,b,c=q
    D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
    if abs(D)<1e-9:return None
    v=((X-a[0])*(c[1]-a[1])-(c[0]-a[0])*(Y-a[1]))/D;w=((b[0]-a[0])*(Y-a[1])-(X-a[0])*(b[1]-a[1]))/D
    return X,Y,np.stack([1-v-w,v,w],-1)
def idmaps(P):
    out={}
    for n in geo.VO:
        sh=geo.MASK[n].shape;Z=np.full(sh,-1e9);I=np.full(sh,-1)
        for pi,p in enumerate(P):
            if not geo.inview(p,n) or p.name=='under':continue
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else -v[:,0]+(1000 if p.name[:3] in('arm','sle') else 0)
            if n=='side' and p.name[:3]=='sle':z=z+100
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
def pushpull(im,m):
    lv=[(im*m[...,None],m.astype(np.float32))]
    while min(lv[-1][0].shape[:2])>2:
        a,b=lv[-1];lv.append((cv2.pyrDown(a),cv2.pyrDown(b)))
    r=lv[-1][0]/np.maximum(lv[-1][1],1e-6)[...,None]
    for a,b in lv[-2::-1]:
        up=cv2.resize(r,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR);k=np.clip(b,0,1)[...,None];r=a+up*(1-k)
    return r
def reject(name,n,art,v):
    """pixels of a part's region that really belong to a neighbour (ink, hair over vest, hand over skirt...)"""
    B,G,R=art[...,0],art[...,1],art[...,2];V=art.max(-1);Sat=V-art.min(-1);H,W_=V.shape
    ox,oy=geo.VO[n];Y=np.arange(H)[:,None]/K+oy+0*V;X=np.arange(W_)[None]/K+ox+0*V
    pink=(R-G>45)&(B>G+4)&(V>120);skin=(R-B>38)&(G>=B-3)&(V>135)&(R-G>18);white=(Sat<45)&(V>105)
    bad=np.zeros_like(v);reach=12
    k=name.split('_')[0]
    if k in('sleeve','apron','bow','tails','leg','arm','neck','ear','locks','pony','head','hair','face'):
        bad|=V<(95 if k in('sleeve','apron','bow','tails','leg') else 80)
    if k not in('head','pony','locks','hair'):bad|=pink
    if k in('skirt','sleeve','apron','belt','buckle','pouch') :bad|=skin&(Y<600)
    if k=='skirt':bad|=((white|((Sat>38)&(V>62)))&(Y<722)&(Y>524))|((V<34)&(Y>524)&(Y<722))|((V<75)&(Y>(742 if n=='side' else 749)));reach=26
    if k=='torso':
        reach=26;bad|=(skin&((Y>404)|(n!='front')))
        if n=='side':bad|=white&(X<1030)&(Y>356)
        if n=='back':bad|=white&(Y>366)
        bad|=(V<40)&(Y<405);bad|=V<32
    if k=='apron':bad|=(Sat>70)&(Y<605);reach=20
    if k in('head','neck') and n!='back':bad|=pink&(Y>303)&(n=='front')
    if k in('belt','buckle'):bad|=white&(k=='belt')&(V>150)
    near=nd.distance_transform_edt(v)<reach
    seed=~v|nd.binary_dilation(~v,iterations=5)
    c=nd.binary_propagation(seed&bad&near&v,mask=bad&near&v)
    hard=np.zeros_like(v)
    if k=='sleeve':hard=nd.binary_dilation((R-B>24)|(V<100),iterations=2)
    if k=='arm':hard=V<115
    if k in('ear','locks'):hard=V<110
    if k=='hair':hard=nd.binary_dilation(((V<140)&(n=='side')&(X>985)&(Y>266-(X-1000)*1.4)&(Y>238))|(skin&((Y>288-(X-1000)*1.4) if n=='side' else (Y>285)))|((V<70)&(Y>(268 if n=='side' else 285))),iterations=1)
    if k=='face':hard=pink|(Y<297)|(V<135)
    if k=='torso' and n=='back':hard=(R-G>13)&(Y>366)
    return nd.binary_dilation(c|(hard&v),iterations=1)
def sources(P):
    ids=idmaps(P);src={}
    for n in geo.VO:
        im=cv2.imread(S+n+'.png',-1);art=im[...,:3].astype(np.float32);mask=im[...,3]>0
        for pi,p in enumerate(P):
            v=(ids[n]==pi)&mask
            thin=p.name in('belt','tails','bow','buckle','locks','tie','ear_L','ear_R') or p.name[:3]=='arm'
            if not v.any():continue
            e=nd.binary_erosion(v,iterations=2 if thin else 3)&~reject(p.name,n,art,v)
            if e.sum()<12:continue
            dist,(iy,ix)=nd.distance_transform_edt(~e,return_indices=True)
            near=art[iy,ix];pp=pushpull(art,e);k=np.clip((dist-5)/8,0,1)[...,None]
            f=near*(1-k)+pp*k
            f=cv2.resize(f,None,fx=SS,fy=SS,interpolation=cv2.INTER_CUBIC)
            src[n,pi]=(f,SS*K,geo.VO[n],(SS-1)/2,cv2.resize(np.exp(-np.maximum(dist-4,0)/7).astype(np.float32),None,fx=SS,fy=SS))
    nm={p.name:i for i,p in enumerate(P)};one=np.ones(FC.ART.shape[:2],np.float32)
    art=FC.ART.astype(np.float32);Bc,Gc,Rc=art[...,0],art[...,1],art[...,2]
    pk=((Rc-Gc>42)&(Bc>Gc-2)).astype(np.uint8);pk[(FC.Ys>250)&((FC.Xs<479)|(FC.Xs>559))&(FC.Ys>272)]=0
    sl=cv2.erode((geo.MASK['front']).astype(np.uint8),np.ones((9,9)));sl=cv2.warpAffine(sl,np.float32([[K/FC.Q,0,(FC.X0-geo.VO['front'][0])*K],[0,K/FC.Q,(FC.Y0-geo.VO['front'][1])*K]]),(art.shape[1],art.shape[0]),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    edge=((sl>0)&(art.max(-1)>95)&((FC.Ys<246)|((abs(FC.Xs-518.8)>41.5)&(FC.Ys<272)))).astype(np.uint8)
    def filled(m):
        _,(iy,ix)=nd.distance_transform_edt(m==0,return_indices=True);return art[iy,ix]
    if 'face' in nm:src['front',nm['face']]=(FC.paint(),FC.Q,(FC.X0,FC.Y0),0,one)
    if 'hair' in nm:src['front',nm['hair']]=(filled(edge),FC.Q,(FC.X0,FC.Y0),0,one)
    if 'bangs' in nm:src['front',nm['bangs']]=(FC.bangs_tex(filled),FC.Q,(FC.X0,FC.Y0),0,one)
    if 'head' in nm:
        sil=cv2.erode((geo.MASK['front']).astype(np.uint8),np.ones((9,9)));sil=cv2.warpAffine(sil,np.float32([[K/FC.Q,0,(FC.X0-geo.VO['front'][0])*K],[0,K/FC.Q,(FC.Y0-geo.VO['front'][1])*K]]),(art.shape[1],art.shape[0]),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        sil[(FC.Ys>302)&(abs(FC.Xs-519)>32-(FC.Ys-302)*.75)]=0;sil[FC.Ys>330]=0;src['front',nm['head']]=(filled(sil),FC.Q,(FC.X0,FC.Y0),0,one)
    for a,i in nm.items():
        if a.endswith('_L') and ('side',nm[a[:-1]+'R']) in src:src['side',i]=src['side',nm[a[:-1]+'R']]
    return src
def bake(P,TR,size):
    """TR: list of (part index, vertex idx triple, uv 3x2, normals 3x3 in (x,up,d))"""
    src=sources(P);tex=np.zeros((size,size,3),np.float32);done=np.zeros((size,size),bool);best=np.full((size,size),-9.)
    C={(n,i):geo.coords(p,n) for n in geo.VO for i,p in enumerate(P)}
    for pi,t,uv,N in TR:
        p=P[pi];r=raster(np.c_[uv[:,0]*size-.5,(1-uv[:,1])*size-.5],(size,size))
        if r is None:continue
        X,Y,B=r;mn=B.min(-1);m=(mn>-.0-1e-6)
        q=np.array([[uv[i,0]*size,uv[i,1]*size] for i in range(3)]);
        # half-texel conservative cover
        e1,e2=q[1]-q[0],q[2]-q[0];area=abs(e1[0]*e2[1]-e1[1]*e2[0]);h=min(area/max(np.linalg.norm(q[(i+1)%3]-q[i]) for i in range(3)),1e9) if area>0 else 1
        m=mn>-min(1.0/max(h,.5),.6)
        m&=mn>best[Y,X]
        if not m.any():continue
        b=B[m];b=np.clip(b,0,1);b/=b.sum(-1,keepdims=True)
        nn=b@N;nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
        cx=np.sign(np.array(p.v)[list(t)][:,0].mean()) or 1
        sd=np.array((p.side[0]*(cx if p.name[-2:] not in('_L','_R') or p.name[:3] in('leg','sho') and 0 else (1 if p.name.endswith('_L') else -1)),p.side[1],0.))
        ws=nn@sd; 
        if p.name[:3] in('arm','sle','leg','sho'):ws=abs(ws)*np.where(ws<0,.8,1)
        W={'front':nn[:,2],'back':-nn[:,2],'side':ws};num=np.zeros((len(b),3));den=np.zeros(len(b))
        for vi,n in enumerate(('front','side','back')):
            if (n,pi) not in src:continue
            f,sc_,o_,h_,cf=src[n,pi];q=b@((C[n,pi][list(t)]/K+geo.VO[n]-np.array(o_))*sc_)+h_
            if sc_==FC.Q:   # hand-drawn 20px/unit art: average 6x6 samples over each texel's footprint
                T=np.c_[uv[:,0]*size,-uv[:,1]*size];Q3=((C[n,pi][list(t)]/K+geo.VO[n]-np.array(o_))*sc_);J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0])
                acc=np.zeros((len(q),3))
                for u_ in(np.arange(6)+.5)/6-.5:
                    for v_ in(np.arange(6)+.5)/6-.5:
                        z=(q+(np.array([u_,v_])*1.15)@J).astype(np.float32)
                        acc+=np.vstack([cv2.remap(f,z[k:k+30000,:1],z[k:k+30000,1:],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for k in range(0,len(z),30000)])
                w=(np.clip(W[n],0,1)*p.bias[vi])**7*(1+1e-3)+1e-9*(p.bias[vi]+.01);num+=acc/36*w[:,None];den+=w;continue
            mx,my=q[:,0:1].astype(np.float32),q[:,1:2].astype(np.float32)
            c=np.vstack([cv2.remap(f,mx[k:k+30000],my[k:k+30000],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for k in range(0,len(mx),30000)])
            k_=np.vstack([cv2.remap(cf,mx[k:k+30000],my[k:k+30000],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,1) for k in range(0,len(mx),30000)])[:,0]
            w=(np.clip(W[n],0,1)*p.bias[vi])**7*(k_**2+1e-3)+1e-9*(p.bias[vi]+.01);num+=c*w[:,None];den+=w
        if den.max()==0:num[:]=(38,38,40);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None];best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    _,(iy,ix)=nd.distance_transform_edt(~done,return_indices=True);tex=tex[iy,ix]
    print('atlas coverage %.2f'%done.mean());return np.clip(tex,0,255)
BAYER=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])/16-.5
def ps1(tex,n):
    s=cv2.resize(tex,(n,n),interpolation=cv2.INTER_AREA);bl=cv2.GaussianBlur(s,(0,0),.8);s=s+(s-bl)*.5
    d=np.tile(BAYER,(n//4,n//4))[...,None]*6
    return np.clip(np.round((s+d)/255*31),0,31)*255/31

if __name__=='__main__':   # worker: bake.py job.pkl out.npy
    import sys,pickle
    np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
