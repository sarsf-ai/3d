"""pulls the signature-pose shape onto the painted outline: sparse least squares on the vertices, front view"""
import cv2,numpy as np,hashlib,pickle,os,inspect
import geo,art
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
KP=art.KP
HULL=1.8                       # thickness of the outline shell, which has to end on the painted edge
tri=lambda f:[f] if len(f)==3 else [(f[0],f[i],f[i+1]) for i in range(1,len(f)-1)]
STIFF=dict(burn=4,gun=3,hand=1.5,head=3,neck=3,collar=2)
def raster(X,T,sh):
    Z=np.full(sh,-1e9);I=np.full(sh,-1);B=np.zeros((*sh,3),np.float32)
    P=(X[:,:2]-geo.VO['pose'])*KP
    for ti,t in enumerate(T):
        q=P[t];x0,y0=np.maximum(np.ceil(q.min(0)-.5).astype(int),0);x1,y1=np.minimum(np.floor(q.max(0)-.5).astype(int)+1,(sh[1],sh[0]))
        if x1<=x0 or y1<=y0:continue
        a,b,c=q;D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
        if abs(D)<1e-9:continue
        xx=np.arange(x0,x1)+.5;yy=(np.arange(y0,y1)+.5)[:,None];v=((xx-a[0])*(c[1]-a[1])-(c[0]-a[0])*(yy-a[1]))/D;w=((b[0]-a[0])*(yy-a[1])-(xx-a[0])*(b[1]-a[1]))/D;u=1-v-w
        z=u*X[t[0],2]+v*X[t[1],2]+w*X[t[2],2];s=np.s_[y0:y1,x0:x1];m=(u>=0)&(v>=0)&(w>=0)&(z>Z[s]);Z[s][m]=z[m];I[s][m]=ti;B[s][m]=np.stack([u,v,w],-1)[m]
    return I,B
def contour(m):
    m=np.pad(m.astype(np.uint8),2);e=m&(1-cv2.erode(m,np.ones((3,3),np.uint8)));p=np.argwhere(e>0);f=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5);gy,gx=np.gradient(f);n=-np.stack([gx,gy],-1)[p[:,0],p[:,1]];n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    return p[:,::-1]-2.+.5,n
def iou(a,b):return (a&b).sum()/(a|b).sum()
def fit(P,iters=16):
    A=P+geo.HELD['Right']+geo.HELD['Left'];off=np.cumsum([0]+[len(p.x) for p in A]);X=np.concatenate([np.array(p.x,float) for p in A]);pid=np.concatenate([[i]*len(p.x) for i,p in enumerate(A)])
    T=np.array([[off[i]+k for k in t] for i,p in enumerate(A) for f in p.f for t in tri(f)]);im,M=geo.ART['pose'][:2]
    key=hashlib.md5(X.round(3).tobytes()+T.tobytes()+M.tobytes()+open(__file__,'rb').read()).hexdigest();cf=geo.WORK+'fit_'+key[:12]+'.npy'
    if os.path.exists(cf):X=np.load(cf)
    else:
        N=len(X);E=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1),axis=0);tp,tn=contour(M);tt=cKDTree(tp);kb=[geo.base(p) for p in A];hull=np.array([1. if k=='gun' else 0 if k in('lock','burn','ear') else HULL for k in kb]);st=np.array([STIFF.get(k,1) for k in kb],float)[pid];X0=X.copy()
        for it in range(iters):
            I,B=raster(X,T,M.shape);m=I>=0;ctr,cn=contour(m);px=np.floor(ctr).astype(int);lim=max(32*.85**it,7)
            if it%5==0 or it==iters-1:print('fit',it,'IoU inside the shell %.4f'%iou(m,cv2.erode(M.astype(np.uint8),cv2.getStructuringElement(2,(2*round(HULL*KP)+1,)*2))>0),flush=True)
            ti=I[px[:,1],px[:,0]];bc=B[px[:,1],px[:,0]];h=hull[pid[T[ti,0]]]*KP
            rows=[];d1,j1=tt.query(ctr+cn*h[:,None]);ok=(d1<lim)&((cn*tn[j1]).sum(1)>.3);g=np.nonzero(ok)[0];rows.append((g,j1[ok],np.ones(len(g))))
            d2,j2=cKDTree(ctr+cn*h[:,None]).query(tp);ok=(d2<lim)&((tn*cn[j2]).sum(1)>.3);g=np.nonzero(ok)[0];rows.append((j2[g],g,np.ones(len(g))*.7))
            c=np.concatenate([r[0] for r in rows]);t=np.concatenate([r[1] for r in rows]);w=np.concatenate([r[2] for r in rows])
            r=(tp[t]-tn[t]*h[c][:,None]-ctr[c])/KP;n=tn[t];tg=np.c_[-n[:,1],n[:,0]];ri=[];ci=[];va=[];rhs=[];k=0
            for dr,wd in((n,1.),(tg,.12)):
                W=w*wd;L=len(c)
                for a in range(3):
                    v=T[ti[c],a]
                    for ax in(0,1):ri.append(np.arange(L)+k);ci.append(v*2+ax);va.append(W*bc[c,a]*dr[:,ax])
                rhs.append(W*(r*dr).sum(1));k+=L
            ls=1.6*np.sqrt(st[E[:,0]])
            for ax in(0,1):
                L=len(E);ri+=[np.arange(L)+k]*2;ci+=[E[:,0]*2+ax,E[:,1]*2+ax];va+=[ls,-ls];rhs.append(np.zeros(L));k+=L
            for ax in(0,1):ri.append(np.arange(N)+k);ci.append(np.arange(N)*2+ax);va.append(np.full(N,.25));rhs.append(.0*np.ones(N));k+=N
            J=coo_matrix((np.concatenate(va),(np.concatenate(ri),np.concatenate(ci))),shape=(k,2*N)).tocsr();s=spsolve((J.T@J).tocsc(),J.T@np.concatenate(rhs)).reshape(-1,2);X[:,:2]+=s*.9
        for f in os.listdir(geo.WORK):
            if f.startswith('fit_'):os.remove(geo.WORK+f)
        np.save(cf,X);print('moved: mean %.2f max %.2f units'%(np.linalg.norm(X-X0,axis=1).mean(),np.linalg.norm(X-X0,axis=1).max()))
    for i,p in enumerate(A):p.x=X[off[i]:off[i+1]]
    I,_=raster(X,T,M.shape);np.save(geo.WORK+'ids.npy',np.where(I>=0,pid[T[I,0]],-1));return P
