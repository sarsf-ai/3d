"""high-poly version: python3 src/high.py  (also rebuilds the standard models through build.py)
base cage -> Catmull-Clark with creases -> refit to the painted outline -> folds and fittings raised from the art -> 4096 texture from ref/art_8x.webp"""
import os,sys,time
import build,geo,bake,bpy,bmesh,cv2,numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from geo import K,Part,base
t0=time.time();log=lambda *a:print('HIGH %.0fs'%(time.time()-t0),*a,flush=True);SIZE=int(os.environ.get('HSIZE',4096));HK=8.
HARD=dict(strap=55,belt=50,sling=50,buckle=35,jambiya=70,scabbard=70,guard=40,pouch=50,case=50,dagger=35,hidden=22,plate=50,pad=50,spaulder=40,lame=40,bracer=70)      # crease above this angle
THICK=dict(coat=1.7,cape=1.4,plate=1.5);LEVEL=dict(coat=3,cape=3,leg=3,torso=3,hood=3,cowl=3,wrap=3,sleeve=3,arm=3,boot=3,sash=3,hand=2,tail=3,bracer=3,pelvis=1,void=3,strap=2,jambiya=3,scabbard=3,spaulder=3,pad=3,lame=2)
RELIEF=dict(cowl=1.5,wrap=1.2,sash=1.2,sleeve=1.1,leg=1.1,hood=.35,torso=.8,arm=.9,coat=.9,cape=1.,tail=1.,belt=.9,strap=.8,sling=.7,boot=.9,bracer=.9,plate=.8,spaulder=.9,lame=.8,pad=.8,pouch=1.,case=.8,flask=.5,jambiya=.3,scabbard=.35,hand=.35,guard=.15)
# ---------------------------------------------------------------- cage: consistently oriented, cloth with real thickness
def orient(p):
    bm=bmesh.new();V=[bm.verts.new(build.W(*v)) for v in p.v];fs=[];seen=set()
    for f in p.f:
        if frozenset(f) in seen:continue
        seen.add(frozenset(f));fs.append(bm.faces.new([V[i] for i in f]))
    bm.verts.index_update();bmesh.ops.recalc_face_normals(bm,faces=fs)
    for f in fs:f.normal_update()
    if p.kind=='sheet':
        aw=build.W(*p.away);s=0
        for f in fs:
            c=f.calc_center_median()-aw
            if p.name[:4]=='coat':c.z=0
            s+=np.sign(f.normal.dot(c))*f.calc_area()
    else:
        A=sum(f.calc_area() for f in fs);c=sum((f.calc_center_median()*f.calc_area() for f in fs),build.Vector())/A;s=sum((f.calc_center_median()-c).dot(f.normal)*f.calc_area() for f in fs)
    F=[[v.index for v in f.verts][::1 if s>=0 else -1] for f in fs];bm.free();return F
def vnormals(v,F):
    """area-weighted vertex normals, in sheet axes, pointing out of the surface"""
    o=np.zeros_like(v)
    for f in F:
        a=v[list(f)];n=sum(np.cross(a[i]-a[0],a[i+1]-a[0]) for i in range(1,len(f)-1))
        for i in f:o[i]+=n
    return o/(np.linalg.norm(o,axis=1,keepdims=True)+1e-9)
def cage(p):
    F=orient(p);v=np.array(p.v,float);inner=[0]*len(F);k=base(p)
    if p.kind=='sheet':
        n=vnormals(v,F);n=-n if np.sum((v-np.array(p.away))*n*(1,0 if k=='coat' else 1,1))<0 else n;m=len(v);E={}
        for f in F:
            for a,b in zip(f,f[1:]+f[:1]):E[a,b]=1
        v=np.r_[v,v-n*THICK[k]];rim=[[b,a,a+m,b+m] for a,b in E if (b,a) not in E];inner+=[1]*len(F)+[0]*len(rim);F=F+[[i+m for i in f[::-1]] for f in F]+rim
    if k=='hood':inner[-p.lining-10:]=[1]*(p.lining+10)
    return v,F,inner
class M:pass
def subdiv(m):
    """one Catmull-Clark step on ragged polygons with semi-sharp creases; face-corner uvs follow linearly"""
    nc=len(m.c);fs=m.face;nf=fs[-1]+1;cnt=np.bincount(fs);st=np.r_[0,np.cumsum(cnt)[:-1]];i=np.arange(nc);nx=np.where(i+1<(st+cnt)[fs],i+1,st[fs]);pv=np.where(i>st[fs],i-1,(st+cnt)[fs]-1);V=m.v;nv=len(V)
    avg=lambda idx,val,n:np.stack([np.bincount(idx,val[:,d],n) for d in range(val.shape[1])],1)/np.maximum(np.bincount(idx,minlength=n),1)[:,None]
    fp=avg(fs,V[m.c],nf);a,b=m.c,m.c[nx];key=np.minimum(a,b).astype(np.int64)*nv+np.maximum(a,b);ue,e=np.unique(key,return_inverse=True);e0,e1=ue//nv,ue%nv;ne=len(ue);na=np.bincount(e,minlength=ne)
    if m.sharp is None:m.sharp=sharpness(m,V,fs,e,e0,e1,na,nx,st,cnt)
    s=np.where(na!=2,9.,m.sharp(ue) if callable(m.sharp) else m.sharp);w=np.clip(s,0,1)[:,None];mid=(V[e0]+V[e1])/2;sm=(mid+avg(e,fp[fs],ne))/2;ep=mid*w+sm*(1-w)
    n=np.bincount(np.r_[e0,e1],minlength=nv)[:,None];Q=avg(m.c,fp[fs],nv);R=avg(np.r_[e0,e1],np.r_[mid,mid],nv);vs=(Q+2*R+(n-3)*V)/np.maximum(n,1)
    cr=s>0;ce=np.r_[e0[cr],e1[cr]];co=np.r_[e1[cr],e0[cr]];k=np.bincount(ce,minlength=nv);ws=np.clip(np.bincount(ce,np.r_[s[cr],s[cr]],nv)/np.maximum(k,1),0,1)[:,None];o=avg(ce,V[co],nv);vc=.75*V+.25*o;vv=vs.copy()
    q=k==2;vv[q]=(vs*(1-ws)+vc*ws)[q];q=(k>2)|m.corner;vv[q]=(vs*(1-ws)+V*ws)[q]
    r=M();r.v=np.r_[vv,ep,fp];r.c=np.stack([m.c,nv+e,nv+ne+fs,nv+e[pv]],1).ravel();r.face=np.repeat(np.arange(nc),4);u=m.uv;fu=avg(fs,u,nf);r.uv=np.stack([u,(u+u[nx])/2,fu[fs],(u+u[pv])/2],1).reshape(-1,2);r.inner=m.inner[fs];r.corner=np.r_[m.corner,np.zeros(ne+nf,bool)]
    N=len(r.v);h=np.maximum(s-1,0);kk=np.r_[e0*N+nv+np.arange(ne),e1*N+nv+np.arange(ne)];hh=np.r_[h,h];g=hh>0;kk,hh=kk[g],hh[g];o=np.argsort(kk);kk,hh=kk[o],hh[o]
    def look(ue,kk=kk,hh=hh):
        if not len(kk):return np.zeros(len(ue))
        j=np.clip(np.searchsorted(kk,ue),0,len(kk)-1);return np.where(kk[j]==ue,hh[j],0)
    r.sharp=look;r.thr=m.thr;return r
def sharpness(m,V,fs,e,e0,e1,na,nx,st,cnt):
    """crease the cage edges that bend more than the part's limit, and pin sharp points such as torn hems"""
    nf=len(st);a=V[m.c]-V[m.c[st]][fs];b=V[m.c[nx]]-V[m.c[st]][fs];cr=np.cross(a,b);N=np.stack([np.bincount(fs,cr[:,d],nf) for d in range(3)],1);N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9
    S=np.stack([np.bincount(e,N[fs][:,d],len(e0)) for d in range(3)],1);ang=np.degrees(2*np.arccos(np.clip(np.linalg.norm(S,axis=1)/2,0,1)));thr,val=m.thr;s=np.where((na==2)&(ang>thr),val,0.)
    D={}
    for x,y in zip(np.r_[e0[s>0],e1[s>0]],np.r_[e1[s>0],e0[s>0]]):D.setdefault(x,[]).append(y)
    for x,l in D.items():
        if len(l)==2:
            p,q=V[l[0]]-V[x],V[l[1]]-V[x]
            if p@q/(np.linalg.norm(p)*np.linalg.norm(q)+1e-9)>-.55:m.corner[x]=True
    return s
def start(v,F,inner,uv,k):
    m=M();m.v=v;m.c=np.concatenate([np.array(f) for f in F]);m.face=np.repeat(np.arange(len(F)),[len(f) for f in F]);m.uv=uv;m.inner=np.array(inner);m.corner=np.zeros(len(v),bool);m.sharp=None;m.thr=(HARD[k],3 if k in('hidden','dagger') else 1.6) if k in HARD else (70,1.5) if k in('coat','cape','tail','hood','sleeve') else (200,0);return m
def refine(v,F,inner,uv,k):
    c=v.copy()
    for it in range(3):      # move the cage so that the smooth surface still runs through the measured points
        m=start(c,F,inner,uv,k)
        for _ in range(2):m=subdiv(m)
        c+=(v-m.v[:len(v)])*.7;d=c-v;l=np.linalg.norm(d,axis=1,keepdims=True);c=v+d*np.minimum(1,(.8 if k in('strap','sling','belt') else 5)/(l+1e-9))
    m=start(c,F,inner,uv,k)
    for _ in range(LEVEL.get(k,2)):m=subdiv(m)
    return m
# ---------------------------------------------------------------- uv layout on the cage
P0=build.P
def remodel(p):
    """places where the standard model fakes a shape with paint"""
    k=base(p)
    if k=='hood':      # the lip turns back into the dark
        for i in range(len(p.v)-11,len(p.v)):
            x,y,d=p.v[i]
            if abs(x)<20:p.v[i]=(x,y-5,d-3)
        R=[[5+11*r+j for j in(0,1,2,3,4,5,10,9,8,7,6)] for r in range(5)];lip=list(range(len(p.v)-11,len(p.v)))      # black lining just inside the hood
        q=lambda i:p.add(p.v[i][0]*.92,200+(p.v[i][1]-200)*(.93 if p.v[i][1]<200 else 1),p.v[i][2]*.92);n0=len(p.f);N=[lip]+[[q(i) for i in r] for r in R[1:]];sp=[q(i) for i in range(5)]+[N[-1][5]]
        for a,b in zip(N,N[1:]):p.loft(a,b,False)
        p.loft(N[-1][:6],sp,False);p.loft(N[-1][5:],sp[::-1],False)
        for s in(0,10):o=[r[s] for r in R]+[0];i_=[r[s] for r in N]+[sp[0]];p.loft(o,i_,False)
        p.lining=len(p.f)-n0
    if k=='cowl':      # collar high enough at the sides to meet the hood
        for i in range(13):
            x,y,d=p.v[i];t=min(1,max(0,(abs(x)-8)/14));p.v[i]=(x*(1-.07*t),y-9*t*(d>-20),d)
    G_=dict(strap=1.3,sling=2.2,belt=.6).get(k)
    if G_:
        for i,(x,y,d) in enumerate(p.v):l=np.hypot(x/60,(d-6)/45)+1e-9;p.v[i]=(x+G_*x/60/l,y,d+G_*(d-6)/45/l)
    if k=='buckle':
        n=14;c=(-5.5,377.5);p.v=[(c[0]+q*np.cos(a),c[1]+q*.92*np.sin(a),z) for q,z in((9.8,56.5),(9.8,60),(6.6,60),(6.6,56.5)) for a in np.arange(n)*2*np.pi/n];p.f=[(r*n+i,r*n+(i+1)%n,(r+1)%4*n+(i+1)%n,(r+1)%4*n+i) for r in range(4) for i in range(n)]
for p in P0:remodel(p)      # the face stays a smooth black mask that shows in profile, as drawn
C=[cage(p) for p in P0];cv=np.concatenate([c[0] for c in C]);me=bpy.data.meshes.new('cage');o=0;F=[];pid=[]
for i,(v,f,_) in enumerate(C):F+=[[j+o for j in q] for q in f];pid+=[i]*len(f);o+=len(v)
me.from_pydata([build.W(*v) for v in cv],[],F);ob=bpy.data.objects.new('cage',me);build.sc.collection.objects.link(ob);bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True)
def ed(*ops):
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT')
    if me.uv_layers:bpy.ops.uv.select_all(action='SELECT')
    for f,k in ops:f(**k)
    bpy.ops.object.mode_set(mode='OBJECT')
ed((bpy.ops.uv.smart_project,dict(angle_limit=np.deg2rad(46),island_margin=.001)),(bpy.ops.uv.average_islands_scale,{}));inn=np.concatenate([c[2] for c in C]);uv=me.uv_layers[0].data;sf=dict(hood=1.3,void=.45,cowl=1.2,hand=1.35,pelvis=.2,strap=1.2,dagger=1.5,buckle=1.5,jambiya=1.3,hidden=1.2,spaulder=1.1)
for f in me.polygons:
    for l in f.loop_indices:uv[l].uv*=sf.get(base(P0[pid[f.index]]),1.)*(.4 if inn[f.index] else 1)
ed((bpy.ops.uv.pack_islands,dict(rotate=True,scale=True,margin_method='FRACTION',margin=.0012,shape_method='CONCAVE')));U=np.zeros(len(me.loops)*2);me.uv_layers[0].data.foreach_get('uv',U);U=U.reshape(-1,2);assert len(me.polygons)==len(F);bpy.data.objects.remove(ob);log('uv')
# ---------------------------------------------------------------- refine every part
H=[];G=[];l=0
for p,(v,f,i_) in zip(P0,C):
    n=sum(map(len,f));m=refine(v,f,i_,U[l:l+n],base(p));l+=n;h=Part(p.name,p.views['front'],p.views['side'],p.views['back'],p.kind,p.away,p.lim);h.f=m.c.reshape(-1,4);h.v=m.v;H.append(h);G.append(m)
log('quads',sum(len(h.f) for h in H))
def sil(P,n):
    r=np.zeros(geo.MASK[n].shape,np.uint8)
    for p in P:
        if geo.inview(p,n):
            q=np.round(geo.coords(p,n)*16).astype(np.int32)[p.f]
            for t in q:cv2.fillConvexPoly(r,t,1,shift=4)
    return r>0
geo.sil=sil;iou=lambda:' '.join('%s %.4f'%(n,(lambda r,m:(r&m).sum()/(r|m).sum())(sil(H,n),geo.MASK[n])) for n in geo.VO)
TG={n:cKDTree(geo.cont(nd.binary_fill_holes(geo.MASK[n]))) for n in geo.VO}
def edges(h):e=np.sort(np.r_[h.f[:,:2],h.f[:,1:3],h.f[:,2:4],h.f[:,[3,0]]],1);return np.unique(e,axis=0)
ED=[edges(h) for h in H];NB=[np.maximum(np.bincount(e.ravel(),minlength=len(h.v)),1)[:,None] for h,e in zip(H,ED)]
def near(x,e,nb):return np.stack([np.bincount(e[:,0],x[e[:,1],d],len(x))+np.bincount(e[:,1],x[e[:,0],d],len(x)) for d in range(x.shape[1])],1)/nb
def fit(rounds):
    for it in range(rounds):
        S={n:cKDTree(geo.cont(sil(H,n))) for n in geo.VO}
        for h,e,nb in zip(H,ED,NB):
            if base(h) in('void','pelvis','buckle','dagger','strap','guard'):continue
            mv=np.zeros_like(h.v);w=np.zeros_like(h.v)
            for n in geo.VO:
                if not geo.inview(h,n):continue
                q=geo.coords(h,n);on=S[n].query(q)[0]<2;dist,j=TG[n].query(q);on&=dist<min(h.lim,5)*K;dl=(TG[n].data[j]-q)/K
                ax=dict(front=(0,1),back=(0,-1),side=(2,1))[n];mv[on,ax[0]]+=dl[on,0]*ax[1];w[on,ax[0]]+=1;mv[on,1]+=dl[on,1];w[on,1]+=1
            m=mv/np.maximum(w,1);d=m.copy();a=(w>0)*.7+.03
            for _ in range(45):d=(a*m+near(d,e,nb))/(a+1)      # spread the correction smoothly into the surface
            h.v=h.v+d*.8
            if base(h)=='boot':h.v[:,1]=np.minimum(h.v[:,1],geo.GY)
fit(5);log('refit',iou())
def normals(h):
    a=h.v[h.f];n=np.cross(a[:,2]-a[:,0],a[:,3]-a[:,1]);o=np.stack([np.bincount(h.f.ravel(),np.repeat(n[:,d],4),len(h.v)) for d in range(3)],1);o/=np.linalg.norm(o,axis=1,keepdims=True)+1e-9;return o,n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-9)
# the Parts use x,y(down),d(forward): a mirrored frame, so Blender's outward winding gives an inward cross product here
NO=[tuple(-q for q in normals(h)) for h in H]
# ---------------------------------------------------------------- art sources: masks from the standard bake, pixels from the 8x art
big=cv2.imread(geo.S+'art_8x.webp').astype(np.float32);R=HK/K;orig=bake.fill;cap={}
src=bake.sources(P0,masks=cap);HS={};log('sources')
for key,(f,g,o_,cf) in src.items():
    if key not in cap:continue
    e,e1=cap[key];h_,w_=int(f.shape[0]*R),int(f.shape[1]*R);off=((np.array(o_)-(155,142))+.5/K)*HK-.5;B=cv2.warpAffine(big,np.float32([[1,0,-off[0]],[0,1,-off[1]]]),(w_,h_),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    u_=np.clip(nd.distance_transform_edt(~e)/26,0,1)[...,None].astype(np.float32);f=f*(1-u_)+np.median(f[e],0).astype(np.float32)*u_ if base(P0[key[1]])!='void' else f      # far from any paint: the part's plain colour
    L=lambda a:cv2.warpAffine(a,np.float32([[R,0,0],[0,R,0]]),(w_,h_),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);al=lambda e:np.clip(L(cv2.GaussianBlur(e.astype(np.float32),(0,0),1))*2.4-.9,0,1)[...,None]
    if key[0]=='side' and base(P0[key[1]]) in('sash','coat','torso'):e=nd.binary_erosion(e,iterations=5);a=cv2.GaussianBlur(al(e),(0,0),14)[...,None]
    else:a=al(e)
    hf=L(f)*(1-a)+B*a;a=al(e1);hg=L(g)*(1-a)+B*a;Y=hf.mean(-1);ht=np.clip((cv2.GaussianBlur(Y,(0,0),7)-cv2.GaussianBlur(Y,(0,0),32))/17,-1.2,1.);sm=cv2.GaussianBlur(cv2.resize(cv2.erode(cv2.dilate(f,np.ones((9,9))),np.ones((5,5))),(w_,h_)),(0,0),16);HS[key]=(hf,hg,o_,L(cf),ht,sm)
nm={p.name:i for i,p in enumerate(P0)}
for a,i in nm.items():
    if a.endswith('_L') and ('side',nm.get(a[:-1]+'R',-1)) in HS:HS['side',i]=HS['side',nm[a[:-1]+'R']]
def rm(im,q):
    o=[cv2.remap(im,q[k:k+30000,:1].astype(np.float32),q[k:k+30000,1:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for k in range(0,len(q),30000)];return np.concatenate(o)[:,0]
def look(pi,x,n,inner,relief=False):
    """art colour (or relief height) at surface points x with normals n"""
    p=P0[pi];k=base(p);n=np.where(inner[:,None]>0,-n,n);cx=np.sign(x[:,:1].mean()) if p.name[-2:] in('_L','_R') else np.sign(x[:,0]);ws=n[:,0]*(cx if np.ndim(cx) else cx)
    if p.name[-2:] in('_L','_R'):ws=abs(ws)*np.where(ws<0,.7,1)
    W=dict(front=n[:,2],back=-n[:,2],side=ws);see=np.maximum(abs(n[:,2]),abs(n[:,0]) if p.views['side'] else 0);lo=.25 if k in geo.ARM else .2;t=np.clip((see-lo)/.2,0,1)[:,None];num=np.zeros((len(x),1 if relief else 3));den=np.zeros(len(x));box=k in('pouch','case')
    for v,bi in p.views.items():
        if (v,pi) not in HS or bi<=0:continue
        hf,hg,o_,cf,ht,sm=HS[v,pi];c=x[:,0]+geo.CX if v=='front' else geo.BX-x[:,0] if v=='back' else geo.SX+x[:,2];w_=W[v]
        if box and v=='front':z=x[:,2];s_=abs(n[:,0])>.7;c=np.where(s_,x[:,0].min()+(z-z.min())/np.ptp(z)*np.ptp(x[:,0])+geo.CX,c);w_=np.where(s_,1,w_)
        q=(np.c_[c,x[:,1]]-np.array(o_))*HK;w=(np.clip(w_,0,1)*bi)**7*(rm(cf,q)**2+1e-3)+1e-9*(bi+.01)
        if relief:a=rm(ht,q)[:,None]*t
        else:s_=np.clip((w_[:,None]-(.5 if k in geo.ARM else .35))/.25,0,1);a=(rm(hf,q)*(1-s_)+rm(hg,q)*s_)*t+rm(sm,q)*(1-t)
        num+=a*w[:,None];den+=w
    if den.max()==0:return np.zeros((len(x),1)) if relief else np.tile((38.,32,34),(len(x),1))
    return num/den[:,None]
# ---------------------------------------------------------------- relief
for i,(h,m,e,nb) in enumerate(zip(H,G,ED,NB)):
    r=RELIEF.get(base(h),0)
    if not r:continue
    iv=np.zeros(len(h.v));np.maximum.at(iv,h.f.ravel(),np.repeat(m.inner,4));z=look(i,h.v,NO[i][0],iv*0,True)*(1-iv)[:,None]
    for _ in range(2):z=z*.6+.4*near(z,e,nb)
    h.v=h.v+NO[i][0]*z*r
log('relief',iou());fit(2);log('refit',iou())
# ---------------------------------------------------------------- texture
tex=np.zeros((SIZE,SIZE,3),np.float32);done=np.zeros((SIZE,SIZE),bool);N2=[tuple(-q for q in normals(h)) for h in H]
for i,(h,m) in enumerate(zip(H,G)):
    u=m.uv.reshape(-1,4,2)*SIZE;u=np.stack([u[...,0]-.5,SIZE-u[...,1]-.5],-1);px=[];bc=[];fi=[]
    for j,q in enumerate(u):
        for tri,ix in(((0,1,2),0),((0,2,3),1)):
            r=bake.raster(q[list(tri)],(SIZE,SIZE))
            if r is None:continue
            X,Y,B=r;k_=(B>-.02-.6/max(np.ptp(q[:,0])+np.ptp(q[:,1]),1.2)).all(-1);px.append(Y[k_]*SIZE+X[k_]);b4=np.zeros((k_.sum(),4));b4[:,list(tri)]=B[k_];bc.append(b4);fi.append(np.full(len(b4),j))
    if not px:continue
    px=np.concatenate(px);bc=np.concatenate(bc);fi=np.concatenate(fi);s=np.argsort(np.sort(bc,1)[:,1],kind='stable');px,bc,fi=px[s],bc[s],fi[s];bc=np.clip(bc,0,1);bc/=bc.sum(1,keepdims=True);f=h.f[fi];x=np.einsum('ij,ijk->ik',bc,h.v[f]);n=np.einsum('ij,ijk->ik',bc,NO[i][0][f]);n=n*.75+NO[i][1][fi]*.25;n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;inn_=m.inner[fi]
    tex.reshape(-1,3)[px]=look(i,x,n,inn_)*np.where(inn_>0,bake.INNER.get(base(h),1),1)[:,None];done.reshape(-1)[px]=1
log('texture, atlas coverage %.2f'%done.mean());tex=np.clip(bake.fill(tex,done),0,255).astype(np.uint8);cv2.imwrite(build.OUT+'/textures/assassin_high_%d.png'%SIZE,tex,[cv2.IMWRITE_PNG_COMPRESSION,9])
# ---------------------------------------------------------------- blender objects
def obj(name,idx):
    me=bpy.data.meshes.new(name);o=0;V=[];F=[];uv=[];pa=[];sr=[];inr=[]
    for i in idx:h=H[i];V.append(h.v);F.append(h.f+o);uv.append(G[i].uv);pa+=[i]*len(h.f);sr+=range(len(h.v));inr.append(G[i].inner);o+=len(h.v)
    V=np.concatenate(V);F=np.concatenate(F);me.from_pydata(np.c_[V[:,0]*build.SC,-V[:,2]*build.SC,(geo.GY-V[:,1])*build.SC].tolist(),[],F.tolist());me.uv_layers.new(name='UVMap').data.foreach_set('uv',np.concatenate(uv).ravel())
    for n,d,v in(('part','FACE',pa),('src','POINT',sr),('inner','FACE',np.concatenate(inr))):me.attributes.new(n,'INT',d).data.foreach_set('value',np.array(v,np.int32))
    me.validate();ob=bpy.data.objects.new(name,me);build.sc.collection.objects.link(ob);me.shade_smooth();me.set_sharp_from_angle(angle=np.deg2rad(48));return ob
hi=obj('Assassin_High',range(len(H)));hi.data.materials.append(build.mat('Assassin_High_Mat','assassin_high_%d.png'%SIZE));build.skin(hi,H)
ol=hi.copy();ol.data=hi.data.copy();ol.name=ol.data.name='Assassin_High_Outline';build.sc.collection.objects.link(ol);b=bmesh.new();b.from_mesh(ol.data);lp=b.faces.layers.int['part'];li=b.faces.layers.int['inner'];bmesh.ops.delete(b,geom=[f for f in b.faces if f[li] or base(H[f[lp]]) in('void','pelvis','buckle')],context='FACES');b.normal_update()
for v,c in [(v,v.co+v.normal*build.SC*.75) for v in b.verts]:v.co=c
for f in b.faces:f.normal_flip()
b.to_mesh(ol.data);b.free();ol.data.materials.clear();ol.data.materials.append(bpy.data.materials['Outline_Mat']);dm=ol.modifiers.new('d','DECIMATE');dm.ratio=.3;bpy.context.view_layer.objects.active=ol;bpy.ops.object.modifier_move_to_index(modifier='d',index=0);bpy.ops.object.modifier_apply(modifier='d')
for o in(hi,ol):
    for a in('part','src','inner'):
        if a in o.data.attributes:o.data.attributes.remove(o.data.attributes[a])
tc=lambda o:sum(len(p.vertices)-2 for p in o.data.polygons);log('TRIS high',tc(hi),'outline',tc(ol))
def glb(objs,path,anim=False):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:o.select_set(True)
    bpy.context.view_layer.objects.active=objs[0];bpy.ops.export_scene.gltf(filepath=path+'.glb',export_format='GLB',use_selection=True,export_animations=anim,export_animation_mode='NLA_TRACKS',export_image_format='JPEG',export_image_quality=95,export_rest_position_armature=True)
ro=build.ro;t=bpy.data.materials['Outline_Mat'].node_tree
if not any(n.type=='BACKGROUND' for n in t.nodes):ol.data.materials[0]=build.mat('Outline_High_Mat',(.006,.005,.007))
glb([ro,hi],build.OUT+'/assassin_high');glb([ro,hi,ol],build.OUT+'/assassin_high_outline');log('glb')
build.poses();glb([ro,hi,ol],geo.WORK+'rigtest_high',True);glb([ro,hi],geo.WORK+'rigtest_high_plain',True);build.unpose()
build.export([ro,hi],build.OUT+'/assassin_high',fbx=True);build.export([ro,hi,ol],build.OUT+'/assassin_high_outline',fbx=True);bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=build.OUT+'/assassin.blend',compress=True);log('done')
