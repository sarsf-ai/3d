"""python3 tools/cut.py SHEET.png -> ref/*.png (RGBA cut-outs) and work/g_*.png (measuring grids)"""
import os,sys,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';k=1.344;os.makedirs(R+'work',exist_ok=True);A=cv2.imread(sys.argv[1])
V={'front':(170,370,475,985),'side':(505,370,1485,985),'back':(1535,370,1835,985)}
# far ear and far legs of the side view: the model is symmetric, the near ones are used for both sides
FAR=[[(1335.5,411),(1364,386),(1370,390),(1359,437),(1337.5,427)],[(869,703),(894,709),(870,766),(803,828),(781,852),(779,875),(792,918),(818,919),(845,957),(806,963),(800,951),(792,943),(783,931),(752,926),(743,895),(740.5,868),(743,854),(768,828),(843,761)],
    [(1149.5,751),(1180,736),(1170,835),(1172,870),(1170,887),(1184,919),(1211,922),(1238,959),(1210,962),(1198,947),(1185,932),(1157,928),(1143.5,891),(1144.5,835)]]
prev=[]
for n,(a,b,c,d) in V.items():
    q=A[int(b*k):int(d*k),int(a*k):int(c*k)].copy();h=cv2.cvtColor(q,cv2.COLOR_BGR2HSV).astype(int)
    bg=((h[...,2]>190)&(h[...,1]<50)).astype(np.uint8);p=np.pad(bg,1,constant_values=1);nl,l,st,_=cv2.connectedComponentsWithStats(p,connectivity=4);out=l==l[0,0]
    for i in range(1,nl):
        if st[i][4]>(250 if n!='item' else 400) and (n=='item' or b+st[i][1]/k>640):out|=l==i      # gaps between the legs
    m=(~out)[1:-1,1:-1].astype(np.uint8);m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3)))
    for q_ in FAR if n=='side' else():cv2.fillPoly(m,[np.round((np.array(q_,float)-(a,b))*k).astype(np.int32)],0)
    nl,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8);keep=[1+np.argmax(s[1:,4])] if n!='item' else [i for i in range(1,nl) if s[i,4]>800];m=np.isin(l,keep).astype(np.uint8)
    cv2.imwrite(R+f'ref/{n}.png',np.dstack([q,m*255]));v=np.where(m[...,None]>0,q,(255,0,255)).astype(np.uint8);ys,xs=np.nonzero(m);print(n,'x %.1f-%.1f y %.1f-%.1f'%(a+xs.min()/k,a+xs.max()/k,b+ys.min()/k,b+ys.max()/k));prev.append(v)
H=max(p.shape[0] for p in prev);cv2.imwrite(R+'work/prev.png',np.hstack([cv2.copyMakeBorder(p,0,H-p.shape[0],0,8,0) for p in prev]))
def g(n,a,b,c,d,s,st=10,im=A):
    o=cv2.resize(im[int(b*k):int(d*k),int(a*k):int(c*k)],(int((c-a)*s),int((d-b)*s)),interpolation=cv2.INTER_CUBIC);ov=o.copy()
    for x in range((a//st+1)*st,c,st):
        X=int((x-a)*s);cv2.line(ov,(X,0),(X,9999),(255,0,0) if x%(5*st) else (0,0,255),1)
        if x%(2*st)==0:cv2.putText(ov,str(x),(X-12,12),0,.42,(0,0,220),1)
    for y in range((b//st+1)*st,d,st):
        Y=int((y-b)*s);cv2.line(ov,(0,Y),(9999,Y),(255,0,0) if y%(5*st) else (0,0,255),1);cv2.putText(ov,str(y),(0,Y+4),0,.42,(0,0,220),1)
    cv2.imwrite(R+f'work/g_{n}.png',cv2.addWeighted(o,.62,ov,.38,0))
for a in(('fhead',180,378,460,690,6),('fbody',180,560,460,980,4),('shead',1150,378,1480,740,6),('smid',830,440,1200,760,5),('srear',505,460,920,830,4),('slegs',670,640,1250,980,4),('back',1545,378,1825,980,4)):g(*a)
