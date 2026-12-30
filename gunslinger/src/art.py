"""the signature-pose art as one picture: full-body drawing, with the detail of the close-up warped onto it -> ref/art.png (RGBA, KP px per unit)"""
import os,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';K=1.344;KP=3.2;PX,PY=1433.5,222.          # picture x of the body axis, y of the first row
X0=1285.
def build():
    A=cv2.imread(R+'ref/pose.png',-1);s=KP/K;H,W=int(A.shape[0]*s),int(A.shape[1]*s)
    flat=lambda q:np.where(q[...,3:]>0,q[...,:3],255).astype(np.uint8)
    a=cv2.resize(flat(A),(W,H),interpolation=cv2.INTER_CUBIC);ma=cv2.resize(A[...,3],(W,H),interpolation=cv2.INTER_CUBIC)
    B=cv2.imread(R+'ref/bust.png',-1);sx,sy=2.3,2.36;M=np.float32([[sx*K/KP,0,((X0-PX)*sx+522-190)*K],[0,sy*K/KP,((222-227)*sy+223-215)*K]]);h=int((535-222)*KP)
    f=cv2.WARP_INVERSE_MAP;b=cv2.warpAffine(flat(B),M,(W,h),flags=cv2.INTER_CUBIC|f,borderValue=(255,)*3)
    g=lambda q:cv2.GaussianBlur(cv2.cvtColor(q,cv2.COLOR_BGR2GRAY),(0,0),1.5);fl=None
    d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);d.setFinestScale(1);d.setPatchSize(16);d.setPatchStride(4);d.setVariationalRefinementAlpha(60);d.setGradientDescentIterations(60)
    fl=d.calc(g(a[:h]),g(b),None);fl=cv2.GaussianBlur(cv2.medianBlur(fl,5),(0,0),4)
    yy,xx=np.mgrid[:h,:W].astype(np.float32);w=cv2.remap(b,xx+fl[...,0],yy+fl[...,1],cv2.INTER_CUBIC,borderValue=(255,)*3)
    return a,ma,w,fl
def compose():
    a,ma,w,fl=build();h=w.shape[0];H,W=a.shape[:2];B=cv2.imread(R+'ref/bust.png',-1);sx,sy=2.3,2.36;M=np.float32([[sx*K/KP,0,((X0-PX)*sx+522-190)*K],[0,sy*K/KP,((222-227)*sy+223-215)*K]])
    mb=cv2.warpAffine(B[...,3],M,(W,h),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP);yy,xx=np.mgrid[:h,:W].astype(np.float32);mb=cv2.remap(mb,xx+fl[...,0],yy+fl[...,1],cv2.INTER_CUBIC)
    k=np.clip((500-(PY+np.arange(H)/KP))/8,0,1)[:,None].astype(np.float32);w=np.pad(w,((0,H-h),(0,0),(0,0)));mb=np.pad(mb,((0,H-h),(0,0)));k[:2]=1
    im=a*(1-k[...,None])+w*k[...,None];m=((ma*(1-k)+mb*k)>127).astype(np.uint8)
    _,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);m=l==1+np.argmax(s[1:,4]);cv2.imwrite(R+'ref/art.png',np.dstack([im.clip(0,255).astype(np.uint8),m.astype(np.uint8)*255]));return im,m
_F=None
def bust2art(q):
    '''close-up picture coordinates (2000px sheet) -> units of the full-body drawing (x from the axis, y)'''
    global _F
    if _F is None:
        f=R+'work/flow.npy'
        if not os.path.exists(f):np.save(f,build()[3])
        _F=np.load(f)
    q=np.asarray(q,float);sx,sy=2.3,2.36;p0=np.c_[((q[:,0]-522)/sx+PX-X0)*KP,((q[:,1]-223)/sy+227-222)*KP];p=p0.copy()
    for _ in range(12):
        m=p.astype(np.float32).reshape(-1,1,2);d=np.stack([cv2.remap(_F[...,i],m[...,0],m[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0] for i in(0,1)],1);p=p0-d
    return np.c_[p[:,0]/KP+X0-PX,p[:,1]/KP+222]
if __name__=='__main__':compose()
