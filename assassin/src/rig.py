"""bones and skin weights, in sheet units (x, y down, d forward). Core bone names match Brida's"""
import numpy as np
SH,EL,WR=(58,278,-6),(119,334,-5),(175,389,-1)
def bones():
    B=[('Hips',None,(0,420,8),(0,392,8)),('Spine','Hips',(0,392,8),(0,335,6)),('Chest','Spine',(0,335,6),(0,254,-3)),('Neck','Chest',(0,254,-3),(0,226,-2)),('Head','Neck',(0,226,-2),(0,150,0))]
    for s,k in((1,'Left'),(-1,'Right')):
        q=lambda *v:(s*v[0],v[1],v[2])
        B+=[(k+'Shoulder','Chest',q(14,264,-4),q(*SH)),(k+'UpperArm',k+'Shoulder',q(*SH),q(*EL)),(k+'LowerArm',k+'UpperArm',q(*EL),q(*WR)),(k+'Hand',k+'LowerArm',q(*WR),q(191,406,0)),(k+'Fingers',k+'Hand',q(191,406,0),q(206,432,1)),(k+'Thumb',k+'Hand',q(173,397,12),q(178,419,28)),
            (k+'UpperLeg','Hips',q(33,428,7),q(46,548,1)),(k+'LowerLeg',k+'UpperLeg',q(46,548,1),q(54,655,-7)),(k+'Foot',k+'LowerLeg',q(54,655,-7),q(64,682,30)),(k+'Toes',k+'Foot',q(64,682,30),q(73,684,57)),
            (k+'CoatFront',k+'UpperLeg',q(30,406,50),q(38,530,58)),(k+'CoatBack',k+'UpperLeg',q(26,406,-28),q(28,530,-50))]
    return B+[('Cape1','Chest',(57,260,-43),(60,316,-50)),('Cape2','Cape1',(60,316,-50),(70,368,-57)),('Cape3','Cape2',(70,368,-57),(92,436,-70))]
sm=lambda v,a,b:float(np.clip((v-a)/(b-a),0,1)**2*(3-2*np.clip((v-a)/(b-a),0,1)))
def chain(v,st):  # st: [(bone, blend start, blend end)...]
    w={st[0][0]:1.}
    for n,a,b in st[1:]:
        k=sm(v,a,b);w={q:z*(1-k) for q,z in w.items()};w[n]=k
    return w
def weights(name,x,y,d):
    s='Left' if x>0 else 'Right';ax=abs(x);k=name.split('_')[0]
    if k in('hood','void'):return {'Head':1}
    if k=='cowl':return chain(-y,[('Chest',0,0),('Neck',-256,-236),('Head',-232,-220)])
    if k in('torso','strap'):
        w=chain(-y,[('Hips',0,0),('Spine',-386,-356),('Chest',-340,-308)]);q=sm(ax,36,62)*.5*(1-sm(y,272,310));w={a:b*(1-q) for a,b in w.items()};w[s+'Shoulder']=q;return w
    if k=='dagger':return {'Chest':1}
    if k in('pad','spaulder'):q=.45*sm(ax,48,88);return {s+'Shoulder':.85-q,s+'UpperArm':q,'Chest':.15}
    if k=='lame':return {s+'UpperArm':.8,s+'Shoulder':.2}
    t=(ax-58)*.737+(y-278)*.676      # along the arm
    if k=='hidden' or k=='bracer' or (k=='plate' and ax<178):return {s+'LowerArm':1}
    if k=='plate':return {s+'LowerArm':.5,s+'Hand':.5}
    if k in('arm','sleeve'):return chain(t,[(s+'Shoulder',0,0),(s+'UpperArm',-14,16),(s+'LowerArm',70,98)])
    if k=='hand':
        if d>9 and ax<186 and y>391 and (ax-172)*.7-(y-397)*.3<8:return {s+'Hand':1} if y<396 else {s+'Thumb':1}
        return chain(t,[(s+'LowerArm',0,0),(s+'Hand',156,166),(s+'Fingers',181,189)])
    if k=='coat':
        q=.9*sm(y,404,505);f=sm(d,-22,26);c=sm(ax,0,16) if d<-20 else 1;o='Right' if s=='Left' else 'Left';r={'Hips':1-q}
        for a,z in((s,.5+.5*c),(o,.5-.5*c)):
            if z>0:r[a+'CoatFront']=q*f*z;r[a+'CoatBack']=q*(1-f)*z
        return r
    if k=='tail':q=.9*sm(y,404,505);return {'Hips':1-q,'RightCoatFront':q}
    if k=='cape':return chain(y,[('Chest',0,0),('Cape1',252,284),('Cape2',304,332),('Cape3',356,386)])
    if k=='leg':return chain(y,[('Hips',0,0),(s+'UpperLeg',425,500),(s+'LowerLeg',532,566)])
    if k=='pelvis':q=.6*sm(y,440,505);l=sm(x,-16,16);return {'Hips':1-q,'LeftUpperLeg':q*l,'RightUpperLeg':q*(1-l)}
    if k=='wrap':return chain(y,[(s+'LowerLeg',0,0),(s+'Foot',648,672)])
    if k=='boot':
        if y<656 and d<14:return {s+'LowerLeg':.6,s+'Foot':.4}
        return chain(d,[(s+'Foot',0,0),(s+'Toes',24,40)])
    return {'Hips':1}
