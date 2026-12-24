"""High-detail head: painted face canvas, face relief mesh, hair shell, cut-out bangs."""
import cv2,numpy as np
import os;S=os.path.dirname(os.path.abspath(__file__))+'/../ref/';Q=20;X0,Y0=463,203   # canvas: 20 px per sheet unit
ART=cv2.resize(cv2.imread(S+'headhi.png'),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
H,W=ART.shape[:2];PX=lambda pts:np.round((np.array(pts,float)-[X0,Y0])*Q*16).astype(np.int32)
yy,xx=np.mgrid[:H,:W];Ys=yy/Q+Y0;Xs=xx/Q+X0
def spline(p,n=14,closed=False):
    p=np.array(p,float);q=np.vstack([p[-1:],p,p[:2]]) if closed else np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]);o=[]
    for i in range(1,len(q)-2):
        t=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=q[i-1:i+3];o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return np.vstack(o+([] if closed else [p[-1:]]))
def comp(im,m,col): 
    m=np.clip(m,0,1)[...,None];im[:]=im*(1-m)+np.array(col,float)[...,::-1]*m if np.ndim(col)==1 else im*(1-m)+col*m
def poly(p,blur=.8):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[PX(p)],255,cv2.LINE_AA,4);return cv2.GaussianBlur(m,(0,0),blur).astype(np.float32)/255
def line(p,w,taper=True,blur=.8):
    p=spline(p);m=np.zeros((H,W),np.uint8);n=len(p)
    for i in range(n-1):
        t=i/(n-1);k=w*(min(1,.35+3*min(t,1-t)) if taper else 1);cv2.line(m,tuple(map(int,PX(p[i]))),tuple(map(int,PX(p[i+1]))),255,max(1,int(round(k*Q))),cv2.LINE_AA,4)
    return cv2.GaussianBlur(m,(0,0),blur).astype(np.float32)/255
EYES=[dict(up=[(528.5,283.75),(531,280.2),(533,277.9),(535.5,276.5),(539.5,275.5),(543.5,275.5),(546.5,276.2),(549,277.8),(550.6,278.7),(551.9,278.6)],
  lo=[(551.9,278.6),(551.2,279.8),(549.9,280.3),(548,279.5),(546,278.6),(543.5,277.7),(539.5,277.35),(536,277.7),(533.5,279),(531,281.3),(528.5,283.75)],
  wing=[(549.6,280),(550.3,280.1),(551,279.8)],under=[(549.7,280.2),(548.3,283),(546,285.4),(543.4,286.9)],ticks=[[(545,286.2),(547.2,286.8)],[(544,287),(546.5,288.1)]],
  inner=[(532.5,286.8),(535,287.4)],white=[(530.3,283),(531.3,285.5),(533.5,286.8),(538.5,287.3),(543.4,286.8),(546,285.3),(548.2,283),(549.6,280.4)],iris=(538.7,281.2,5.65,6.45),pupil=(538.75,281.3),
  crease=[(529.5,278.6),(530.6,276.8),(532,275.3),(534.5,274.1),(540,273.4),(545.6,273.9)],crease2=[(529.4,280.2),(531,277.4),(533.5,276)],dir=1,brow=[(527.3,270.8),(529.3,267.2),(533.5,266.5),(538,266.1),(542,266),(546,266.2),(548.5,267.2),(551,268.9),(550.5,269.5),(546.5,269.3),(542,269.3),(538,269.5),(532,270.2)],**{'in':530}),
 dict(up=[(485.8,279.2),(487.8,278.8),(489.8,278),(491.7,276.8),(494.5,276),(498,275.8),(501.5,276.4),(504.5,277.4),(507,279.4),(509.6,283.75)],
  lo=[(509.6,283.75),(507.4,281.6),(505,279.5),(502,278.2),(498,277.8),(494,278.3),(491,279.7),(489,280.8),(487.4,280.3),(485.8,279.2)],
  wing=[(488.8,280.6),(487.4,280.2),(485.9,279.2)],under=[(489.1,280.6),(490,283.5),(491.8,286),(494,287.5),(495.6,288.1)],ticks=[[(493.4,287.2),(492.1,288.8)]],
  inner=[(502.8,287.8),(505.4,287.2)],white=[(507.9,283),(507.1,285.6),(504.5,287.2),(500,287.8),(495.4,287.9),(492,286),(490.1,283.4),(489.2,280.9)],iris=(499.55,281.55,5.75,6.5),pupil=(499.7,281.8),
  crease=[(490.8,275.1),(494.5,274.1),(499.5,273.9),(504,274.8),(506.8,276.6),(508.6,278.6)],crease2=[(505,277.2),(507,278.4),(508.8,280.2)],dir=-1,brow=[(513.2,270.8),(510,268.5),(505,267),(499.5,266.6),(493,267),(489.5,267.8),(487,269.3),(488,270),(490,270.2),(498,270.1),(505,270),(510,270.4)],**{'in':508.4})]
def paint():
    import bake
    B,G,R=[ART[...,i].astype(float) for i in range(3)]
    face=poly(spline([(481,240),(481,285),(484,300),(490,312),(500,322),(510,329),(519,332),(528,329),(538,322),(548,312),(554,300),(556,285),(556,240)],closed=True))>.5
    ok=(R-B>28)&(G>B)&(R>232)&(G>192)&(R-G<50)&face&(Ys>288)
    ok|=(R-B>28)&(G>B)&(R>225)&(abs(Xs-519)<8)&(Ys>279)
    ok&=~((abs(Xs-519.1)>9)&(Ys<291.5))
    feat=((abs(Xs-519)<11.5)&(abs(Ys-316)<6.5))|((abs(Xs-518.8)<7.5)&(Ys>288)&(Ys<310))
    ok=cv2.erode(ok.astype(np.uint8),np.ones((9,9)))>0;ok|=feat
    c=bake.pushpull(ART.astype(np.float32),ok).astype(np.float64);sm=cv2.GaussianBlur(c,(0,0),6);c=np.where(feat[...,None],c,sm)
    # forehead: clean skin plus the soft shadow cast by the bangs
    k=np.clip((286-Ys)/8,0,1);comp(c,k,(244,211,188));comp(c,np.clip((279-Ys)/14,0,1)*.45,(222,176,146))
    for E in EYES:
        up,lo=spline(E['up']),spline(E['lo']);lash=np.vstack([up,lo]);cx,cy,rx,ry=E['iris'];px,py=E['pupil']
        # everything below the lash line, used to clip iris and white exactly under the lid
        under=poly(np.vstack([lo,[(lo[-1][0],291),(lo[0][0],291)]]))
        comp(c,cv2.GaussianBlur(poly(np.vstack([spline(E['crease']),up if (up[0][0]>up[-1][0])==(E['crease'][-1][0]<E['crease'][0][0]) else up[::-1]])),(0,0),9)*.28,(228,164,144))
        w=poly(np.vstack([spline(E['white']),lo if np.hypot(*(lo[0]-E['white'][-1]))<np.hypot(*(lo[-1]-E['white'][-1])) else lo[::-1]]))
        soft=np.clip((Xs-E['in'])*E['dir']/3.2,0,1);w=cv2.GaussianBlur(w,(0,0),2)*soft
        comp(c,w,(249,249,251));comp(c,w*np.clip((282.2-Ys)/4.5,0,1)*.55,(172,178,196))
        r=np.sqrt(((Xs-cx)/rx)**2+((Ys-cy)/ry)**2);disc=np.clip((1-r)/.05,0,1)*under;ring=np.clip((.885-r)/.07,0,1)*under
        comp(c,disc,(8,20,44))
        t=np.clip((Ys-(cy-4))/9.6,0,1);st=[(52,78,150),(38,98,176),(58,146,212),(132,212,244)]
        comp(c,ring,np.stack([np.interp(t,[0,.42,.68,1],[q[i] for q in st]) for i in(2,1,0)],-1))
        comp(c,ring*np.clip((cy-2.2-Ys)/2.2,0,1)*.45,(34,44,96))
        for ox,w_,o in((-1.5,1.9,.9),(1.5,1.9,.9),(0,2.1,.8)):
            g=np.exp(-((Xs-px-ox)/w_)**4-((Ys-py-1.75)/.95)**4);comp(c,g*ring*o,(218,250,255))
        comp(c,ring*np.exp(-((Ys-py-3.4)/.45)**2)*.35,(70,160,205))
        comp(c,np.clip((1-np.hypot((Xs-px)/1.3,(Ys-py)/1.75))/.3,0,1)*under,(32,44,104))
        comp(c,cv2.GaussianBlur(poly(lash+[0,-.45]),(0,0),4)*.75,(118,62,56));comp(c,poly(lash),(24,18,22))
        comp(c,line(E['wing'],.45),(24,18,22));comp(c,line(E['under'],.42),(58,30,30))
        for q in E['ticks']:comp(c,line(q,.32),(84,46,42))
        comp(c,line(E['inner'],.3)*.6,(150,96,84))
        comp(c,line(E['crease'],.36),(112,58,50));comp(c,line(E['crease2'],.28)*.75,(150,88,76))
        br=np.array(E['brow'],float);comp(c,poly(br,1.4),(140,82,80))
        e=np.vstack([br,br[:1]]);m=np.zeros((H,W),np.uint8);cv2.polylines(m,[PX(e)],False,255,6,cv2.LINE_AA,4);comp(c,cv2.GaussianBlur(m,(0,0),1.2)/255.*.85,(78,38,40))
    # crisp mouth / nose lines over the soft art
    comp(c,line([(510.2,316),(514,315.5),(519.1,315.7),(524.2,315.5),(528.2,315.9)],.42)*.85,(128,60,52))
    for s in(1,-1):comp(c,line([(519.1+s*1.4,305.6),(519.1+s*2.6,304.4),(519.1+s*3.8,304.9)],.4)*.7,(140,80,66))
    return np.clip(c,0,255).astype(np.float32)
BANGS=[(485,232),(482.4,236),(478.2,245),(475.6,255),(475.6,266),(477.6,276),(480.8,284),(484.5,291.3),(490.6,298.7),(488,293.5),(485.8,285.8),(484.9,277),(485.3,269),
(487,273.3),(489.8,278),(490,273.5),(489.4,267),(490.2,261),(491.7,253.5),(492.4,261),(493.5,268),(494.4,273.5),(495.4,277),(496.5,273.5),(497.7,268),(500.5,262),(503.2,255),(506,247),
(505,255),(504.5,262),(504.4,270),(504.6,277.3),(506.2,272.5),(509.5,268),(512.6,262),(515.5,255),(517.7,246),(517.2,254),(516.2,262),(514.6,269),(511.8,278.4),(515.5,274.5),(519,270),(522.5,264.3),(525.4,258.8),
(524.6,264),(523.2,269.5),(520.1,277),(523.7,273),(527.1,268.3),(530,262),(532,255),(533.5,243.5),(535.2,252),(537.2,261),(538.6,269),(539.5,276),(541,269.5),(542.2,262),(543.1,250.5),(544.6,256.5),(545.9,263),(546.6,269),(546.6,275),
(548.3,270.5),(549.4,266),(550.7,260),(551.7,265),(552.2,273),(552,280.5),(551,287),(549.4,292),(547,297.6),(551.8,293),(555,286.6),(557,281),(559.6,274.5),(561.6,265),(561.6,255),(558.8,245),(554,236),(551.5,232),(543,233),(531,233.5),(519,233.5),(506,233.5),(494,233)]
def bangs_tex(fill):
    B,G,R=[ART[...,i].astype(float) for i in range(3)]
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[PX(BANGS)],1,8,4)
    ok=(m>0)&(R-G>34)&(R>172)&(B>G-14);ink_in=(m>0)&(Ys<263)      # keep painted strand lines above the brows
    ok=(cv2.erode(m,np.ones((9,9)))>0)&(ok|ink_in)&(Xs>479.5)&(Xs<558.5)
    t=fill(ok.astype(np.uint8)).astype(np.float64);t=np.where((Ys>262)[...,None],cv2.GaussianBlur(t,(0,0),2),t)
    e=np.zeros((H,W),np.uint8);i=next(k for k,q in enumerate(BANGS) if q==(551.5,232))
    cv2.polylines(e,[PX(BANGS[1:i])],False,255,13,cv2.LINE_AA,4)
    comp(t,cv2.GaussianBlur(e,(0,0),1.2)/255.*np.clip((Ys-234)/10,0,1),(74,18,32));return t.astype(np.float32)
