import cv2,numpy as np,geo,itertools
K=1.344;S=geo.S;P=geo.build()
for n,(a,b) in {'front':(195,195),'side':(885,195),'back':(1210,195)}.items():
    m=cv2.imread(S+n+'.png',-1)[...,3]>0;best=[]
    def sil(ox,oy,names=None):
        r=np.zeros(m.shape,np.uint8)
        for p in P:
            v=np.array(p.v)
            if n=='side' and (p.name=='pouch' or p.name.endswith('_L')):continue
            q=np.c_[v[:,0]+519.5,v[:,1]] if n=='front' else np.c_[1540-v[:,0],v[:,1]] if n=='back' else np.array(p.sc)
            q=(q-[a,b])*K+[ox,oy]
            for f in p.f: cv2.fillConvexPoly(r,cv2.convexHull(np.round(q[list(f)]*16).astype(np.int32)),1,shift=4)
        return r>0
    for ox in np.arange(-5,3,1.):
        for oy in np.arange(-3,3,1.):
            r=sil(ox,oy);best.append(((r&m).sum()/(r|m).sum(),ox,oy))
    print(n,sorted(best)[-3:])
