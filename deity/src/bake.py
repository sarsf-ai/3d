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
            q=geo.coords(p,n);v=np.array(p.v);z=v[:,2] if n=='front' else -v[:,2] if n=='back' else v[:,0]*(1 if n=='sideL' else -1)+(1000 if p.name[:3] in('arm','han','bra') else 0)
            if n[:4]=='side':z=z+dict(bra=100,pau=1500,cap=2000,bro=2100).get(p.name[:3],1500 if p.name=='furpad' else 0)
            for f in p.f:
                for t in tris(f):
                    r=raster(q[list(t)],sh)
                    if r is None:continue
                    X,Y,B=r;ins=(B>-1e-6).all(-1);zz=B@z[list(t)];m=ins&(zz>Z[Y,X]);Z[Y[m],X[m]]=zz[m];I[Y[m],X[m]]=pi
        out[n]=I
    return out
FUR=('mane','arm_L','hand_L','leg_L','furskirt','furpad','hoof_L');SKIN=('arm_R','hand_R','leg_R','face','ear');GOLD=('halo','charm_L','charm_R','brooch_L','brooch_R','buckle','pauldron','bracer_L');SMALL=GOLD[:5]+('ear','antler_L','antler_R','hand_L','hand_R','tab','face','skull')
def reject(name,n,art,v):
    """colours inside a part's region that belong to a neighbour, plus the ink line along the border"""
    H,S_,V=[cv2.cvtColor(art.astype(np.uint8),cv2.COLOR_BGR2HSV)[...,i].astype(int) for i in range(3)];d=lambda m,i:nd.binary_dilation(m,iterations=i)
    x0,y0=OFF;yy,xx=np.mgrid[:art.shape[0],:art.shape[1]];xx=xx/K+x0;yy=yy/K+y0;edge=nd.distance_transform_edt(v)<(4 if name in SMALL else 7);bad=d(edge&(V<(45 if name in FUR else 60)),1)&edge;green=(H>60)&(H<95)&(S_>60)&(V>30);gold=(H>=15)&(H<27)&(S_>95)&(V>115);skin=(H<13)&(S_>62)&(V>160);white=(S_<62)&(V>198)
    if name in FUR:bad|=d(green|gold|skin,2)|(d(white,2) if name not in('furpad','hoof_L') and not(name=='furskirt' and n=='back') else False)
    if name in SKIN:bad|=d(green|gold&edge,2)|(edge&white&(name!='face'))
    if name=='leg_R':bad|=(edge&(S_<60))
    if name in('arm_R','hand_R'):bad|=d(gold,3)
    if name=='furskirt' and n=='front':bad|=(xx>534)&(yy<722)      # the pouch is a part of its own
    if name in('furskirt','leg_L') and n=='front':bad|=d((S_<72)&(V>112)&(xx>566)&(yy<806),2)
    if name=='leg_L' and n=='sideL':bad|=yy<np.interp(xx,[938,1065],[824,758])      # the skirt drawn over it
    if name in GOLD[:1]+GOLD[3:5]:bad|=S_<60
    if name in('skirt','underskirt','capelet_L','capelet_R','skull'):bad|=d(green|skin&edge,2)
    if name in('tabard',):bad|=skin
    return bad
def seeds(name,n,art,e):
    """pixels allowed to spread into hidden areas: no ink along the border"""
    V=art.max(-1);t=45 if name in FUR else 110 if name in SKIN else 95 if name in GOLD+('skull','skirt','underskirt','capelet_L','capelet_R','stole_L','stole_R','tab') else 45;s=e.copy()
    for _ in range(1 if name in SMALL else 3):s&=~((nd.distance_transform_edt(s)<3)&(V<t))
    return s,(nd.binary_erosion(s) if s.sum()>400 else s)
def fill(art,e,soft=0,seed=None):
    _,(iy,ix)=nd.distance_transform_edt(~(e if seed is None or not seed.any() else seed),return_indices=True);f=art[iy,ix];f[e]=art[e]
    if soft:   # blur only what was filled in, so borders do not show nearest-pixel stitching
        k=np.clip(nd.distance_transform_edt(~e)/3,0,1)[...,None].astype(np.float32);f=f*(1-k)+cv2.GaussianBlur(f,(0,0),soft)*k
    return f
def sources(P):
    ids=idmaps(P);src={};nm={p.name:i for i,p in enumerate(P)}
    for n in geo.VO:
        full=cv2.imread(S+n+'.png',-1)[...,:3].astype(np.float32)
        for pi,p in enumerate(P):
            if (n=='back' and p.name in('leg_R','foot_R')) or (n=='side' and p.name in('furskirt','leg_L','hoof_L')) or not geo.inview(p,n):continue      # drawn as a beast leg there
            v=(ids[n]==pi)&geo.MASK[n]
            if not v.any():continue
            ys,xs=np.nonzero(v);y0,x0=max(ys.min()-12,0),max(xs.min()-12,0);sl=np.s_[y0:ys.max()+13,x0:xs.max()+13];art=full[sl];v=v[sl];global OFF;OFF=(geo.VO[n][0]+x0/K,geo.VO[n][1]+y0/K)
            small=p.name in SMALL;e=nd.binary_erosion(v,iterations=1 if small else 2)&~reject(p.name,n,art,v);e=e if small else nd.binary_opening(e,iterations=1)
            lb,nl=nd.label(e);sz=np.bincount(lb.ravel());sz[0]=0;e=e&(sz[lb]>=(.004 if small else .02)*sz.max())
            if e.sum()<15:continue
            e0=e;e,sd=seeds(p.name,n,art,e)
            if e.sum()<15:e,sd=e0,e0
            conf=np.exp(-np.maximum(nd.distance_transform_edt(~e)-4,0)/7).astype(np.float32);U=3;f=fill(art,e,3,sd)      # 3x upsample keeps ink lines crisp
            f=cv2.resize(f,None,fx=U,fy=U,interpolation=cv2.INTER_CUBIC);f=np.clip(f+(f-cv2.GaussianBlur(f,(0,0),2.2))*.6,0,255)
            src[n,pi]=(f,K*U,(geo.VO[n][0]+x0/K,geo.VO[n][1]+y0/K),cv2.resize(conf,None,fx=U,fy=U))
    A={n:cv2.imread(S+n+'.png',-1)[...,:3].astype(np.float32) for n in geo.VO}
    def cut(n,x0,y0,x1,y1):ox,oy=geo.VO[n];return A[n][int((y0-oy)*K):int((y1-oy)*K),int((x0-ox)*K):int((x1-ox)*K)]
    def tile(name,views,p,dst,sx=1.,sy=1.):      # mirror-tiled swatch for sides no drawing shows
        p=cv2.resize(p,None,fx=sx*2,fy=sy*2,interpolation=cv2.INTER_CUBIC);w,h=int((dst[2]-dst[0])*K*2),int((dst[3]-dst[1])*K*2);q=np.hstack([p,p[:,::-1]]);q=np.vstack([q,q[::-1]]);q=np.tile(q,(h//q.shape[0]+1,w//q.shape[1]+1,1))[:h,:w]
        for n in views:src[n,nm[name]]=(q.copy(),K*2,(dst[0],dst[1]),np.ones(q.shape[:2],np.float32))
    tile('torso',('sideL',),cut('back',1521,545,1564,594),(930,440,1100,650),1.5,1.5);tile('furskirt',('sideL','side'),cut('back',1521,545,1564,594),(925,640,1100,850),1.7,1.7)
    p=cut('side',1023,597,1047,651).copy();r_,c_=np.mgrid[:p.shape[0],:p.shape[1]];r_=r_/K+597;e_=np.interp(np.arange(len(p))/K+597,[624,651],[1022,1044.5])
    for r,e in enumerate(e_):e=int((e-1023)*K)+1;p[r,:max(e,0)]=p[r,max(e,0)]      # the hand's edge
    p[:8]=p[8];tile('belt',('side','sideL'),p,(930,597,1100,651))
    p=cut('back',1625,778,1665,815);tile('underskirt',('side','sideL'),p,(920,630,1100,910),1.5,1.5);tile('underskirt',('front',),p*np.array((.62,.68,.72)),(340,630,600,910),1.5,1.5)
    # skirt, side: the earlier sheet draws the same skirt without the hand in front of it
    ox,oy=geo.VO['sideL'];a=cut('sideL',930,650,1062,830);hv=a[:, :].astype(np.uint8);h_=cv2.cvtColor(hv,cv2.COLOR_BGR2HSV).astype(int);m=(a.sum(-1)>0)&(cv2.imread(S+'sideL.png',-1)[...,3][int((650-oy)*K):int((830-oy)*K),int((930-ox)*K):int((1062-ox)*K)]>0)
    yy,xx=np.mgrid[:a.shape[0],:a.shape[1]];yy=yy/K+650;xx=xx/K+930;m&=(yy<np.interp(xx,[930,937,1000,1040,1062],[815,813,794,772,748]))&(yy>673)&(xx>np.interp(yy,[650,810],[958,942]));m&=~((h_[...,0]>60)&(h_[...,0]<95)&(h_[...,1]>60));m=nd.binary_erosion(m,iterations=2)
    f=fill(a,m,3);src['side',nm['skirt']]=(cv2.resize(f,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),K*3,(930+0.,650+0.),np.ones((f.shape[0]*3,f.shape[1]*3),np.float32))
    # human leg and sandal, side and back: no drawing shows them (the sheet draws the beast leg there), so they are painted from the front's colours
    s4=4;ys=np.arange(690,960,1/s4);za,zb=950,1075;T=lambda *q:np.interp(ys,[690,755,790,832,870,910,944,960],q);z0,z1=T(964,967,969,970,960,963,969,968),T(1058,1050,1044,1043,1030,1017,1006,1008);x0,x1=T(388,381,382,385,379,383,385,385),T(448,434,430,429,430,423,414,414)
    zz=np.arange(za,zb,1/s4)[None];t=np.clip((zz-z0[:,None])/(z1-z0)[:,None],.1,.9);fx=(x0[:,None]+(x1-x0)[:,None]*t-geo.VO['front'][0])*K;fy=np.repeat((np.maximum(ys,792)[:,None]-geo.VO['front'][1])*K,fx.shape[1],1)
    q=cv2.remap(A['front'],fx.astype(np.float32),fy.astype(np.float32),cv2.INTER_CUBIC);k=np.clip((ys-941)*1.5,0,1)[:,None,None];sm=cv2.GaussianBlur(q[:int((938-690)*s4)],(0,0),sigmaX=5,sigmaY=34,borderType=cv2.BORDER_REPLICATE);sm=np.vstack([sm,np.repeat(sm[-1:],len(q)-len(sm),0)]);q=(sm*(1-k)+q*k).astype(np.float32)
    for n in('side','sideL'):src[n,nm['leg_R']]=(q.copy(),s4,(za,690.),np.ones(q.shape[:2],np.float32))
    SKN,SKD,BR,BD,INK=(118,160,214),(98,136,194),(66,84,106),(50,64,84),(24,28,36);s8=8
    def paint(ox,oy,w,h,polys):
        im=np.zeros((h*s8,w*s8,3),np.uint8);im[:]=SKN
        for c,p,ink in polys:
            p=np.round((np.array(p,float)-(ox,oy))*s8).astype(np.int32);cv2.fillPoly(im,[p],c,cv2.LINE_AA)
            if ink:cv2.polylines(im,[p],True,INK,8,cv2.LINE_AA)
        return im.astype(np.float32)
    st=lambda a,b,w:[(a[0]-w,a[1]),(a[0]+w,a[1]),(b[0]+w,b[1]),(b[0]-w,b[1])]
    im=paint(945,935,130,90,[(SKD,[(945,935),(975,935),(985,1000),(945,1010)],0),(SKD,[(945,1000),(1075,1000),(1075,1010),(945,1010)],0),(BR,st((1012,953),(957,990),6),1),(BR,st((976,957),(1012,1012),5),1),(BR,st((1026,975),(1004,1012),5),1),(BR,[(1034,984),(1043,991),(1042,1012),(1031,1012)],1),(BR,[(945,1009),(1075,1009),(1075,1030),(945,1030)],1),(BD,[(945,1015),(1075,1015),(1075,1030),(945,1030)],0)])
    for n in('side','sideL'):src[n,nm['foot_R']]=(im.copy(),s8,(945.,935.),np.ones(im.shape[:2],np.float32))
    im=paint(1590,935,130,90,[(SKD,[(1660,935),(1720,935),(1720,1010),(1665,1010)],0),(BR,[(1590,978),(1720,978),(1720,987),(1590,987)],1),(BR,[(1590,1009),(1720,1009),(1720,1030),(1590,1030)],1),(BD,[(1590,1015),(1720,1015),(1720,1030),(1590,1030)],0)]);src['back',nm['foot_R']]=(im,s8,(1590.,935.),np.ones(im.shape[:2],np.float32))
    for a in('stole_L','stole_R'):
        f,s_,o_,c=src['front',nm[a]];g=f.mean(-1,keepdims=True);src['back',nm[a]]=((f*.65+g*.35)*np.array((.70,.74,.76)),s_,o_,c)
    f,s_,o_,c=src['front',nm['leg_R']];q=cv2.GaussianBlur(f,(0,0),sigmaX=6,sigmaY=90)*.95;yy=(np.arange(len(f))/s_+o_[1])[:,None,None];k=np.clip((yy-941)/2,0,1);src['back',nm['leg_R']]=((q*(1-k)+f*k).astype(np.float32),s_,o_,c)   # calf: no kneecap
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
        if p.name[:3] in('arm','han','bra'):ws=nn@np.array((p.side[0],p.side[1],0.));ws=abs(ws)*np.where(ws<0,.7,1);wr=wl=ws
        else:wr,wl=-nn[:,0],nn[:,0]
        BI=dict(front=p.bias[0],side=p.bias[1],sideL=p.bias[1],back=p.bias[2] or .3)
        W={'front':nn[:,2],'back':-nn[:,2],'side':wr,'sideL':wl};num=np.zeros((len(b),3));den=np.zeros(len(b));T=np.c_[uv[:,0]*size,-uv[:,1]*size]
        for n in geo.VO:
            if (n,pi) not in src:continue
            f,s_,o_,cf=src[n,pi];Q3=(C[n,pi][list(t)]/K+geo.VO['front' if n=='back' and p.name[:5]=='stole' else n]-np.array(o_))*s_;q=b@Q3;J=np.linalg.pinv(T[1:]-T[0])@(Q3[1:]-Q3[0]);acc=0
            rm=lambda im,z:np.concatenate([cv2.remap(im,z[k:k+30000,:1].astype(np.float32),z[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for k in range(0,len(z),30000)])
            for o in off:acc=acc+rm(f,q+np.array(o)@J)
            w=(np.clip(W[n],0,1)*BI[n])**7*(rm(cf,q)**2+1e-3)+1e-9*(BI[n]+.01);num+=acc/9*w[:,None];den+=w
        if den.max()==0:num[:]=(70,86,98);den[:]=1
        tex[Y[m],X[m]]=num/den[:,None];best[Y[m],X[m]]=mn[m];done[Y[m],X[m]]=1
    print('atlas coverage %.2f'%done.mean());return np.clip(fill(tex,done),0,255)
def flat(P):
    """one colour per triangle, the median pixel of the art under it, for the ~280 tri version"""
    A={n:cv2.imread(S+n+'.png',-1)[...,:3].astype(float) for n in geo.VO};out=[]
    for p in P:
        for f in p.f:
            for t in tris(f):
                if hasattr(p,'paint'):out.append(np.array(p.paint[sum(len(tris(g)) for g in p.f[:p.f.index(f)])+tris(f).index(t)],float));continue
                v=np.array(p.v)[list(t)];N=np.cross(v[1]-v[0],v[2]-v[0]);N/=np.linalg.norm(N)+1e-9;fr='front' if v[:,2].mean()>(-15 if p.name!='mane' else 0) or p.name in('tabard','tab','halo','stole_L','stole_R') else 'back';sd='sideL' if v[:,0].mean()>0 else 'side';col=None
                if p.name in('leg_R','foot_R','furskirt'):order=('front',) if p.name!='furskirt' else ('front','back')
                else:order=(fr,sd,'front','back') if abs(N[2])>.45 or not geo.inview(p,sd) or p.name[:3] in('arm','han','bra') else (sd,fr,'front','back')
                for n in order:
                    r=raster(geo.coords(p,n)[list(t)],geo.MASK[n].shape)
                    if r is None:continue
                    X,Y,B=r;m=(B>.04).all(-1)&geo.MASK[n][Y,X];c=A[n][Y[m],X[m]]
                    if len(c)<4:continue
                    H,S_,V=cv2.cvtColor(c[None].astype(np.uint8),cv2.COLOR_BGR2HSV)[0].astype(int).T;g=(H>=15)&(H<27)&(S_>95)&(V>115);k=V>55
                    if p.name in FUR:k&=~g&(V<190)&((H<24)|(S_<45))
                    if p.name in SKIN:k&=(H<14)&(S_>55)&(V>150) if p.name!='foot_R' else (H<16)&(S_>60)
                    if p.name in GOLD:k&=g
                    if p.name in('skull','tab','skirt','stole_L','stole_R','capelet_L','capelet_R'):k&=(S_<75)&(V>140)
                    if p.name=='tabard':k&=(H>60)&(H<95)
                    if k.sum()<4:continue
                    c=c[k];col=c[np.argsort(c.sum(1))[len(c)//2]];break
                out.append(col if col is not None else out[-1] if out else np.array((90,190,230.)))
    return out
if __name__=='__main__':
    import sys,pickle;np.save(sys.argv[2],bake(*pickle.load(open(sys.argv[1],'rb'))))
