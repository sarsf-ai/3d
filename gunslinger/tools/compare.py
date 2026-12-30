"""renders the signature pose exactly like the full-body drawing, measures the overlap -> work/match.png"""
import os,json,subprocess,cv2,numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../';A=cv2.imread(R+'ref/art.png',-1);H,W=A.shape[:2];SC=1.82/770.5;KP=3.2;h=H/KP*SC;v=dict(y=0,h=h,cy=(998.5-222-H/KP/2)*SC,cx=(1285-1433.5+W/KP/2)*SC)
J=[dict(out=f'm_{n}.png',glb=g,W=W,H=H,bg=b,v=[v]) for n,g,b in(('o','gunslinger_outline.glb',0xffffff),('k','gunslinger_outline.glb',0xff00ff),('p','gunslinger.glb',0xff00ff))];open(R+'work/m.json','w').write(json.dumps(J))
r=subprocess.run(['node',R+'tools/shot.cjs',R+'work/m.json'],capture_output=True,text=True)
if r.returncode:raise SystemExit(r.stderr)
M=A[...,3]>0;iou=lambda a,b:(a&b).sum()/(a|b).sum();S={n:(np.abs(cv2.imread(R+f'work/m_{n}.png').astype(int)-(255,0,255)).sum(-1)>60) for n in 'kp'}
F=cv2.resize(cv2.imread(R+'ref/pose.png',-1)[...,3],(W,H),interpolation=cv2.INTER_CUBIC)>127
print('silhouette IoU: outlined %.4f | plain %.4f | outlined vs the raw full-body drawing %.4f'%(iou(S['k'],M),iou(S['p'],M),iou(S['k'],F)))
o=cv2.imread(R+'work/m_o.png');a=np.where(M[...,None],A[...,:3],255).astype(np.uint8);b=M&S['k'];lab=lambda q:cv2.cvtColor(cv2.GaussianBlur(q,(0,0),2).astype(np.float32)/255,cv2.COLOR_BGR2LAB);dE=np.linalg.norm(lab(o)-lab(a),axis=2)
print('colour: mean dE %.2f | within dE 10: %.4f | within dE 20: %.4f'%(dE[b].mean(),(dE[b]<10).mean(),(dE[b]<20).mean()))
e=np.full_like(a,255);e[M&S['k']]=(225,225,225);e[M&~S['k']]=(0,0,255);e[S['k']&~M]=(255,0,0);q=np.clip(dE*6,0,255).astype(np.uint8)
cv2.imwrite(R+'work/match.png',np.hstack([a,o,e,cv2.applyColorMap(q,cv2.COLORMAP_INFERNO)]))
