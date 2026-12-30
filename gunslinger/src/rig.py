"""joints, skin weights and the crossed-arms base pose, in sheet units (x, y down, d forward)"""
import numpy as np
SH,EL,WR=(84,408,-12),(169,484.5,-16),(254,561,-18)
WRIST=dict(Right=(2,481,104),Left=(-2,481,80))
sm=lambda v,a,b:float(np.clip((v-a)/(b-a),0,1)**2*(3-2*np.clip((v-a)/(b-a),0,1)))
def chain(v,st):  # st: [(bone, blend start, blend end)...]
    w={st[0][0]:1.}
    for n,a,b in st[1:]:
        k=sm(v,a,b);w={q:z*(1-k) for q,z in w.items()};w[n]=k
    return w
def weights(name,x,y,d):
    side='Left' if x>0 else 'Right';ax=abs(x);k_=name.split('_')[0]
    if k_ in('head','hat','brim','ear','hair','lock','burn'):return {'Head':1}
    if k_=='neck':return chain(-y,[('Chest',0,0),('Neck',-385,-362),('Head',-350,-328)])
    if k_=='collar':return chain(-y,[('Chest',0,0),('Neck',-372,-342)])
    s=(ax-84)*.743+(y-408)*.669;t=-(ax-84)*.669+(y-408)*.743      # along the arm and below its axis
    if k_=='torso':
        w=chain(-y,[('Hips',0,0),('Spine',-588,-560),('Chest',-520,-480)]);k=sm(ax,50,84)*.45*(1-sm(y,410,470));w={a:b*(1-k) for a,b in w.items()};w[side+'Shoulder']=k;return w
    if k_=='poncho':
        k=.92*sm(ax,46,118)*(1-sm(t,12,84));sh=.5*sm(ax,40,75)*(1-sm(y,400,470))*(1-k);return {'Chest':1-k-sh,side+'Shoulder':sh,side+'UpperArm':k}
    if k_ in('sleeve','cuff'):return chain(s,[(side+'Shoulder',0,0),(side+'UpperArm',-28,20),(side+'LowerArm',94,134),(side+'Hand',226,240)])
    if k_ in('hand','gun'):return {side+'Hand':1}
    if k_ in('belt','gunbelt','gunbelt2','buckle','round'):return {'Hips':1}
    if k_ in('holster','hstrap','hplate'):return {'Hips':.55,side+'UpperLeg':.45}
    if k_=='pelvis':k=.55*sm(y,640,690);l=sm(x,-24,24);return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if k_=='leg':return chain(y,[('Hips',0,0),(side+'UpperLeg',610,700),(side+'LowerLeg',788,834)])
    if k_=='shaft':return chain(y,[(side+'LowerLeg',0,0),(side+'Foot',935,975)])
    if k_ in('strap','spur'):return {side+'Foot':1}
    if k_=='boot':
        if y<964 and d<6:return {side+'LowerLeg':.5,side+'Foot':.5}
        return chain(d,[(side+'Foot',0,0),(side+'Toes',30,50)])
def arm_pose(k):
    """directions and facing of UpperArm, LowerArm, Hand in the base pose: forearms crossed on the chest, right one in front"""
    s=1 if k=='Left' else -1;a=np.array((s*SH[0],SH[1],SH[2]),float);c=np.array(WRIST[k],float);l1=np.linalg.norm(np.subtract(EL,SH));l2=np.linalg.norm(np.subtract(WR,EL));u=c-a;L=np.linalg.norm(u);u/=L
    p=np.array((s*.55,1,-.1));p-=u*(p@u);p/=np.linalg.norm(p);x=(l1*l1-l2*l2+L*L)/2/L;e=a+u*x+p*np.sqrt(max(l1*l1-x*x,0))
    return [('UpperArm',e-a,(s*.35,-.25,1)),('LowerArm',c-e,(0,0,1)),('Hand',(-s*.917,-.398,.02),(0,0,1))]
def frame(a,n):
    """right-handed frame; input in sheet axes, where y points down"""
    f=lambda v:np.array((v[0],-v[2],-v[1]),float);a=f(a);n=f(n);a/=np.linalg.norm(a);n-=a*(n@a);n/=np.linalg.norm(n);return np.stack([a,n,np.cross(a,n)],1)
def transforms():
    """bone -> (R,t) with posed = R v + t, sheet axes"""
    F=np.array(((1,0,0),(0,0,-1),(0,-1,0)),float);T={}
    for k in('Left','Right'):
        s=1 if k=='Left' else -1;J=[np.array((s*q[0],q[1],q[2]),float) for q in(SH,EL,WR,(292,595,-18))];h=J[0]
        for i,(n,dr,nor) in enumerate(arm_pose(k)):
            R=frame(dr,nor)@frame(J[i+1]-J[i],(0,0,1)).T;R=F.T@R@F;T[k+n]=(R,h-R@J[i]);h=R@J[i+1]+T[k+n][1]
    return T
_T=None
def matrices(W):
    global _T
    _T=_T or transforms();R=np.zeros((len(W),3,3));t=np.zeros((len(W),3))
    for i,w in enumerate(W):
        z=sum(w.values())
        for b,k in w.items():a,c=_T.get(b,(np.eye(3),np.zeros(3)));R[i]+=a*k/z;t[i]+=c*k/z
    return R,t
def pose(V,W):R,t=matrices(W);return np.einsum('nij,nj->ni',R,np.asarray(V,float))+t
def unpose(X,W):R,t=matrices(W);return np.linalg.solve(R,(np.asarray(X,float)-t)[...,None])[...,0]
def elbow(x,a,W,rings=range(2,8),C=500.):
    """per-vertex upper/lower arm split at the elbow that unfolds to a clean tube, while the signature pose stays exactly as drawn"""
    x=np.asarray(x,float);a=np.asarray(a,float);k='Left' if a[:,0].mean()>0 else 'Right';U,L=k+'UpperArm',k+'LowerArm';v=unpose(x,W);n=len(a)//8;W=[dict(w) for w in W]
    u=np.subtract(WR,SH).astype(float);u/=np.linalg.norm(u);u[0]*=np.sign(a[:,0].mean());e1=np.array((0,0,1.));e1-=u*(e1@u);e1/=np.linalg.norm(e1);e2=np.cross(u,e1)
    good=[r for r in(1,2,8,9)];off=np.mean([v[r*8:r*8+8].mean(0)-a[r*8:r*8+8].mean(0) for r in good],0);off-=u*(off@u);m=1 if k=='Left' else -1;ks=np.linspace(0,1,41);best={}
    for r in rings:
        A=a[r*8:r*8+8];c=A.mean(0)+off;r1=np.ptp((A-A.mean(0))@e1)/2;r2=np.ptp((A-A.mean(0))@e2)/2;f=np.radians(255 if m==1 else 105);z=m*np.arange(8)*np.pi/4+f;Q=c+np.outer(np.cos(z)*r1,e1)+np.outer(np.sin(z)*r2,e2)
        for i in range(8):
            j=r*8+i;V=unpose(np.repeat(x[j][None],41,0),[{U:1-q,L:q} for q in ks]);best[j]=((V-Q[i])**2).sum(1)+C*(ks-W[j].get(L,0))**2
    K={j:int(b.argmin()) for j,b in best.items()}
    for _ in range(12):      # neighbours along and around the sleeve agree
        for j,b in best.items():
            r,i=divmod(j,8);nb=[r*8+(i+1)%8,r*8+(i-1)%8,j-8,j+8];q=np.mean([ks[K[o]] if o in K else W[o].get(L,0) for o in nb]);K[j]=int((b+2*C*(ks-q)**2).argmin())
    for j,q in K.items():W[j]={U:float(1-ks[q]),L:float(ks[q])}
    return W
