"""Forest wolf - hand-measured geometry. Units are sheet pixels (2000px-wide sheet).
x: + = its left | y: sheet Y (down, ground=968.5) | d: depth, + = forward (side-view X - 1000)"""
import os,cv2,numpy as np
sin,cos,pi=np.sin,np.cos,np.pi;deg=np.deg2rad
ROOT=os.path.dirname(os.path.abspath(__file__))+'/../';S=ROOT+'ref/';WORK=ROOT+'work/';os.makedirs(WORK,exist_ok=True)
K=1.344;CX=320.;BX=1685.;SX=1000.;GY=968.5;VO={'front':(170,370),'side':(505,370),'back':(1535,370),'sideL':(505,370)};DRAWN=('front','side','back')
FILE=lambda n:S+n.replace('sideL','side')+'.png'      # one side drawing serves both flanks
MASK={n:cv2.imread(FILE(n),-1)[...,3]>0 for n in VO}
class Part:
    def __init__(s,name,side=(1,0),bias=(1,1,1),kind='closed'):
        s.name=name;s.v=[];s.sc=[];s.f=[];s.side=side;s.bias=bias;s.kind=kind
    def add(s,x,y,d,sc=None):
        s.v.append((float(x),float(y),float(d)));s.sc.append(sc if sc else (SX+d,y));return len(s.v)-1
    def loft(s,A,B,closed=True):
        n=len(A)
        for i in range(n if closed else n-1):
            j=(i+1)%n;s.f.append((A[i],A[j],B[j],B[i]))
    def fan(s,c,R):
        for i in range(len(R)):s.f.append((c,R[i],R[(i+1)%len(R)]))
    def mirror(s,name):
        m=Part(name,s.side,s.bias,s.kind);m.v=[(-x,y,d) for x,y,d in s.v];m.sc=list(s.sc);m.f=[tuple(reversed(f)) for f in s.f];return m
def spow(v,p):return np.sign(v)*abs(v)**p
def sect(angs,w,db,df,dw,p,ys):
    """super-elliptic cross-section, angle 0 = front; ys=(back,side,front) heights"""
    o=[]
    for a in angs:
        c=cos(a);k=spow(c,2/p) if abs(c)>1e-9 else 0;x=w*spow(sin(a),2/p) if abs(sin(a))>1e-9 else 0
        o.append((x,ys[1]+(ys[2]-ys[1])*max(k,0)**1.5+(ys[0]-ys[1])*max(-k,0)**1.5,dw+(df-dw)*k if k>=0 else dw+(dw-db)*k))
    return o
def around(half):return [deg(a) for a in half]+[pi]+[-deg(a) for a in half[:0:-1]]
I=lambda y,a:float(np.interp(y,[q[0] for q in a],[q[1] for q in a]))
def tube(p,path,n=6,cap=True):
    """round limb along [(x,y,d,r)...] with parallel-transported rings"""
    P=np.array([q[:3] for q in path],float);R=[q[3] for q in path];u=None;rs=[]
    for i in range(len(P)):
        t=P[min(i+1,len(P)-1)]-P[max(i-1,0)];t/=np.linalg.norm(t)
        if u is None:u=np.cross(t,(0,0,1.) if abs(t[2])<.9 else (1.,0,0))
        u=u-t*(u@t);u/=np.linalg.norm(u);v=np.cross(t,u)
        if R[i]<=0:rs.append(p.add(*P[i]));continue
        rs.append([p.add(*(P[i]+R[i]*(u*cos(a)+v*sin(a)))) for a in np.arange(n)*2*pi/n+pi/n])
    for a,b in zip(rs,rs[1:]):
        if isinstance(b,int):p.fan(b,a)
        else:p.loft(a,b)
    if cap:p.f.append(tuple(rs[0]))
    return rs
def tuft(p,c,tip,w,sink=0,peak=0):
    """fur spike: base centre c, tip, half width w across the direction in the drawing plane"""
    c=np.array(c,float);t=np.array(tip,float);a=t-c;a/=np.linalg.norm(a);c=c-a*sink;n=np.cross(a,(0,0,1.) if abs(a[2])<.7 else (1.,0,0));n/=np.linalg.norm(n);m=np.cross(a,n)
    r=[p.add(*(c+n*w)),p.add(*(c-m*w*.6)),p.add(*(c-n*w)),p.add(*(c+m*w*.6))];p.fan(p.add(*t),r)
    if peak:p.fan(p.add(*(c-a*peak)),r[::-1])
    else:p.f.append(tuple(r))
def ringx(p,T,B,w,n=14,pw=2.3,lo=1.):
    """spine cross-section: top and bottom point (X,y) and half width; lo scales the width of the lower half"""
    T=np.array(T,float);B=np.array(B,float);c=(T+B)/2;h=(T-B)/2;r=[]
    for i in range(n):
        a=2*pi*i/n;k=cos(a);k=spow(k,2/pw) if abs(k)>1e-9 else 0;s=sin(a);s=spow(s,2/pw) if abs(s)>1e-9 else 0;q=c+h*k;r.append(p.add(w*s*(lo if k<-.3 else 1),q[1],q[0]-SX))
    return r
def lofts(p,rs,caps=(1,1)):
    for a,b in zip(rs,rs[1:]):p.loft(a,b)
    for c,r in zip(caps,(rs[0],rs[-1])):
        if c:p.f.append(tuple(r))
def legring(p,y,xi,xo,Xb,Xf,n=10,pw=2.5):
    r=[]
    for i in range(n):
        a=2*pi*i/n;k=cos(a);s=sin(a);k=spow(k,2/pw) if abs(k)>1e-9 else 0;s=spow(s,2/pw) if abs(s)>1e-9 else 0;r.append(p.add(-((xi+xo)/2+(xo-xi)/2*s),y,(Xb+Xf)/2+(Xf-Xb)/2*k-SX))
    return r
def paw(p,secs,claws):
    rs=[]
    for X_,yt,xi,xo,yb in secs:
        m=(xi+xo)/2;w=(xo-xi)/2;rs.append([p.add(-(m+w*q),y,X_-SX) for q,y in((-1,yb),(-1,yt*.45+yb*.55),(-.72,yt+1),(0,yt),(.72,yt+1),(1,yt*.45+yb*.55),(1,yb))])
    lofts(p,rs)
def spikes(p,L,sink=16,k=1.35,peak=0):
    for c,t,w in L:tuft(p,(c[0],c[1],c[2]-SX),(t[0],t[1],t[2]-SX),w*k,sink,peak)
def both(L):return L+[((-c[0],)+c[1:],(-t[0],)+t[1:],w) for c,t,w in L]
def frond(p,a,b,n,l,w,x,dx):
    """fern leaf from (X,y) a to b: flat leaflets either side of the stem"""
    a=np.array(a,float);b=np.array(b,float);t=(b-a)/np.linalg.norm(b-a);nv=np.array((-t[1],t[0]));L=np.linalg.norm(b-a)
    P_=lambda q,u:p.add(x+dx*u,q[1],q[0]-SX)
    for i in range(n):
        u=(i+.35)/(n+.4);c=a+(b-a)*u;ln=l*(1-.55*abs(u-.35)/.65)
        for s in(1,-1):
            tip=c+t*ln*.62+nv*s*ln*.78;p.f.append((P_(c-t*w,u),P_(tip-t*w*.3-nv*s*w,u),P_(tip,u+.05),P_(c+t*w,u)))
    p.f.append((P_(a-nv*1.5,0),P_(b-t*l*.6-nv*2.5,.9),P_(b,1),P_(b-t*l*.6+nv*2.5,.9),P_(a+nv*1.5,0)))
BODY=[((752,556),(744,628),46),((772,530),(757,680),80),((812,514),(806,701),97),((862,505),(868,704),102),((920,512),(916,700),101),((965,509),(968,722),101),((1010,502),(1012,738),103),((1056,486),(1052,744),107),((1100,468),(1096,749),110),((1140,464),(1150,752),111),((1172,457),(1200,727),105),((1200,441),(1236,697),94),((1232,429),(1276,655),85),((1262,424),(1302,622),76),((1292,428),(1326,592),60)]
ROPE=[(0,463,1180),(38,466,1179),(68,478,1177),(87,498,1178),(98,526,1183),(101,556,1195),(97,588,1210),(88,610,1221),(80,630,1232),(65,648,1246),(44,661,1260),(20,669,1269),(0,673,1275)]
def build0():
    P=[]
    p=Part('body',bias=(1.,1.25,1.05));rs=[ringx(p,T,B,w) for T,B,w in BODY];lofts(p,rs)
    spikes(p,[((0,468,1112),(0,449,1101),9),((0,466,1158),(0,447,1150),8),((0,484,1066),(0,475,1053),8),((0,498,1034),(0,483,1026),6),((0,496,1046),(0,486,1039),6),((0,503,1016),(0,489,1006),6),((0,509,976),(0,502,961),7),((0,446,1190),(0,450,1171),8),((0,440,1196),(0,431,1182),8),((0,436,1250),(0,416,1240),9),
        ((0,560,752),(0,549,712),7),((0,730,1024),(0,743,1003),12),((0,716,1212),(0,734,1210),12),((0,650,1278),(0,662,1285),12),((0,616,1306),(0,630,1314),11)])
    spikes(p,both([((58,706,1225),(52,728,1224),11),((46,628,1290),(40,646,1294),10)]));P.append(p)
    # mane: moss-grown fur standing off the shoulders
    p=Part('ruff',bias=(1.2,1.2,1.1));L=[]
    for y,xt,yt,X0,X1 in((520,129,546,1140,1118),(546,125,569,1150,1132),(560,133,592,1160,1140),(585,130,612,1168,1152),(606,121,634,1176,1166),(618,104,641,1190,1186)):L.append(((82 if xt>110 else 74,y+4,X0),(xt,yt,X1),19))
    L+=[((66,512,1134),(110,521,1101),13),((80,535,1132),(114,543,1102),15)];spikes(p,both(L));P.append(p)
    # ------------------------------------------------------------ HEAD: right-hand half of each ring, top to bottom
    H=[[(0,425,1286),(36,428,1284),(66,453,1282),(86,482,1278),(98,519,1276),(92,553,1284),(66,575,1300),(30,590,1316),(0,595,1322)],
       [(0,423,1322),(33,428,1320),(60,452,1316),(78,481,1312),(90,515,1309),(84,546,1314),(62,569,1328),(30,581,1340),(0,584,1344)],
       [(0,434,1356),(26,438,1354),(47,458,1350),(54,484,1350),(57,510,1350),(58,537,1356),(48,560,1362),(24,574,1364),(0,578,1366)],
       [(0,462,1385),(18,464,1383),(31,477,1379),(34,495,1375),(37,512,1377),(42,533,1384),(41,556,1384),(20,554,1384),(0,553,1384)],
       [(0,503,1408),(9,504,1407),(15,508,1402),(19,514,1400),(27,527,1402),(33,544,1406),(33,564,1408),(16,561,1408),(0,560,1408)],
       [(0,519,1432),(9,520,1432),(15,523,1431),(19,530,1430),(24,543,1431),(27,558,1431),(24,571,1431),(12,568,1431),(0,567,1431)],
       [(0,531,1450),(8,532,1449),(12,536,1448),(15,543,1448),(18,552,1448),(18,563,1447),(14,572,1444),(7,570,1444),(0,569,1444)]]
    p=Part('head',bias=(1.15,1,1.));mw=Part('maw');rs=[];ms=[]
    for h_ in H:
        add=lambda q_:[q_.add(-x,y,X_-SX) for x,y,X_ in h_]+[q_.add(x,y,X_-SX) for x,y,X_ in h_[-2:0:-1]]
        rs.append(add(p));ms.append(add(mw))
    n=len(rs[0])
    for k,(a,b) in enumerate(zip(rs,rs[1:])):
        for i in range(n):
            j=(i+1)%n;pal=k>=2 and 6<=i<=9
            (mw if pal else p).f.append(tuple((ms if pal else rs)[k+u][v] for u,v in((0,i),(0,j),(1,j),(1,i))))
    p.f+=[tuple(rs[0]),tuple(rs[-1])]
    ws=[[mw.add(x,y,X_-SX) for x,y in((-w,a),(w,a),(w*.9,b),(-w*.9,b))] for X_,w,a,b in((1348,34,553,564),(1372,30,551,569),(1398,23,556,582),(1417,15,562,592))]      # dark inside, so nothing shows through the gap of the lips
    lofts(mw,ws)
    spikes(p,both([((88,482,1286),(99,483,1270),7),((97,511,1283),(113,520,1261),11),((92,545,1290),(107,554.5,1269),11),((66,568,1306),(69,582,1295),9),((40,424,1296),(30,415,1290),6),((22,424,1300),(16,414,1294),7)]));P+=[p,mw]
    p=Part('jaw',bias=(1,1,.6));t=Part('tongue');J=[(1338,46,560,580),(1370,38,563,584),(1398,29,574,594),(1420,21,582,599),(1433,13,583,596)];rs=[];ts=[]
    for X_,w,a,b in J:
        q=[(-w,a),(-w*.96,(a+b)/2),(-w*.55,b-1),(0,b),(w*.55,b-1),(w*.96,(a+b)/2),(w,a)];rs.append([p.add(x,y,X_-SX) for x,y in q]);ts.append([t.add(x,y,X_-SX) for x,y in((-w,a),(-w*.5,a+3),(0,a+2),(w*.5,a+3),(w,a))])
    for a,b in zip(rs,rs[1:]):p.loft(a,b,False)
    p.f.append(tuple(rs[-1]));p.f.append(tuple(rs[0]))
    for a,b in zip(ts,ts[1:]):t.loft(a,b,False)
    t.kind='up';P+=[p,t]
    p=Part('teeth');spikes(p,both([((24,569,1420),(20,589,1414),4.5),((15,570,1440),(14.5,579,1439),2.4)]),2,1);P.append(p)
    p=Part('teethlow');spikes(p,both([((12,585,1429),(14,571,1430),3.6)]),2,1);P.append(p)
    p=Part('nose',bias=(1.3,1,0));rs=[[p.add(x,y,X_-SX) for x,y in((-w*.6,a),(w*.6,a),(w,a*.55+b*.45),(w*.45,b),(-w*.45,b),(-w,a*.55+b*.45))] for X_,w,a,b in((1445,15,536,567),(1457,17,535,565),(1468,10,541,554))];lofts(p,rs);P.append(p)
    # ears
    p=Part('ear_R',bias=(1.2,1,1));q=[(76,385,1326),(82,390,1331),(90,430,1318),(86,470,1300),(52,451,1330),(42,440,1336),(35,424,1326)];f=[p.add(-x,y,X_-SX) for x,y,X_ in q];b=[p.add(-x,y,X_-SX) for x,y,X_ in((76,386,1322),(82,392,1324),(88,430,1284),(84,472,1282),(56,462,1296),(40,440,1292),(34,424,1290))]
    p.fan(p.add(-68,436,1308-SX),f);p.fan(p.add(-64,436,1273-SX),b);p.loft(f,b);P+=[p,p.mirror('ear_L')]
    # ------------------------------------------------------------ LEGS (right side built, left mirrored)
    p=Part('foreleg_R',bias=(1.1,1,.9));lofts(p,[legring(p,*q) for q in((590,40,92,1112,1180),(620,44,108,1098,1190),(652,46,118,1086,1192),(682,46,122,1079,1186),(712,47,114,1074,1172),(737,50,110,1066,1157),(760,51,114,1073,1149),(800,53,105,1082,1146),(850,59,99.5,1090.5,1142.5),(890,57,101,1092,1141.5),(909,53,102.5,1097,1147),(932,53,107,1108,1156),(943,58,103,1113,1152))])
    spikes(p,[((-80,726,1084),(-84,725,1060),9),((-80,742,1082),(-84,751,1062),9)]);P+=[p,p.mirror('foreleg_L')]
    p=Part('forepaw_R',bias=(1.2,1,.8));paw(p,[(1111,928,55,107,955),(1122,926,54,112,968),(1156,930,52,121,969),(1182,934,51,127,969.5),(1196,948,52,127,969.5),(1203,960,55,123,969)],0);P+=[p,p.mirror('forepaw_L')]
    p=Part('hindleg_R',bias=(1,1,1.1));lofts(p,[legring(p,*q) for q in((566,30,76,775,846),(596,32,92,748,864),(628,34,105,728,876),(662,36,112,723,878),(700,40,113,727,866),(735,46,112,737,852),(760,48,114,737,841),(782,54,107,727,816),(803,57,103,711,793),(824,59,99,693,768),(838,58,98,684,754),(853,56,99,686,741),(873,59,98.5,690.5,738.5),(902,62,99.5,697,744),(929,63.5,104,704,750),(941,67,101,709,746))])
    spikes(p,[((-70,622,744),(-72,637,716),10),((-70,684,740),(-72,699,725),9),((-74,712,746),(-76,728,731),9)]);P+=[p,p.mirror('hindleg_L')]
    p=Part('hindpaw_R',bias=(1,1,1.1));paw(p,[(707,935,63,105,953),(719,927,62,111,967),(750,928,60,121,969),(780,933,58,126,969.5),(791,946,58,126,969.5),(798,959,60,122,969)],0);P+=[p,p.mirror('hindpaw_L')]
    for nm,xs,X_ in(('foreclaw_R',(64,87,107,124),(1204,1207,1200,1176)),('hindclaw_R',(70,89,107,123),(799,802,794,767))):
        p=Part(nm,bias=(1.2,1,.5));spikes(p,[((-x,954,X0-11),(-x,972,X0+2),6) for x,X0 in zip(xs,X_)],0,1.1,8);P+=[p,p.mirror(nm[:-1]+'L')]
    # ------------------------------------------------------------ TAIL
    p=Part('tail',bias=(.8,1.15,1.2));T=[(764,560,20,20),(722,576,25,25),(694,626,35,36),(680,684,42,45),(657,726,45,49),(620,762,44,45),(583,788,33,35),(545,804,15,17)];c=np.array([t[:2] for t in T]+[(515,812)],float);rs=[]
    for i,(X_,y,r,w) in enumerate(T):
        t=c[min(i+1,8)]-c[max(i-1,0)];t/=np.linalg.norm(t);nv=np.array((t[1],-t[0]))      # towards the upper edge
        rs.append([p.add(w*sin(a),y+nv[1]*r*cos(a)*-1,X_-SX+nv[0]*r*cos(a)*-1) for a in np.arange(10)*pi/5])
    lofts(p,rs,(1,0));p.fan(p.add(0,812,515-SX),rs[-1])
    spikes(p,[((0,598,690),(0,589,669),9),((0,652,662),(0,659,631),11),((0,704,630),(0,721,590),11),((0,748,580),(0,757.5,545),10),((0,740,690),(0,760,700),10),((0,792,656),(0,811,649),11),((0,806,610),(0,826,578),12)])
    spikes(p,both([((40,690,674),(47,704,664),10),((44,736,652),(56,762,634),12),((34,780,604),(38,800,586),10)]));P.append(p)
    # ------------------------------------------------------------ NECKLACE
    p=Part('rope',bias=(1.2,1,1));R=ROPE+[(-x,y,X_) for x,y,X_ in ROPE[-2:0:-1]];n=len(R);Q=np.array(R,float)-(0,0,SX);rs=[]
    for i in range(n):
        t=Q[(i+1)%n]-Q[i-1];t/=np.linalg.norm(t);o=Q[i]-(0,560,215);o=o-t*(o@t);o/=np.linalg.norm(o);u=np.cross(t,o);rs.append([p.add(*(Q[i]+5.6*(o*cos(a)+u*sin(a)))) for a in np.arange(6)*pi/3])
    for i in range(n):p.loft(rs[i],rs[(i+1)%n])
    P.append(p);p=Part('knots',bias=(1.2,1,1))
    for x,y,X_,t in((87,498,1178,(5,14,2)),(101,552,1193,(2,14,5)),(91,604,1217,(-6,14,7))):
        t=np.array(t,float)/np.linalg.norm(t)*6
        for s in(1,-1):tube(p,[(s*x-s*t[0],y-t[1],X_-SX-t[2],9.5),(s*x+s*t[0],y+t[1],X_-SX+t[2],9.5)],6);p.f.append(tuple(range(len(p.v)-6,len(p.v))))
    P.append(p);p=Part('fangs',bias=(1.2,1,.8))
    for s in(1,-1):
        for L in([(72,624,1239,5),(74,630,1238,9),(82,648,1228,8),(86,662,1220,4.5),(82,673,1217,0)],[(41,652,1264,5),(42,658,1264,9),(46,676,1258,8.5),(45,694,1252,5),(42,707,1247,0)]):tube(p,[(s*x,y,X_-SX,r) for x,y,X_,r in L],6)
    tube(p,[(x,y,X_-SX,r) for x,y,X_,r in((0,662,1281,7),(0,668,1282,10),(0,680,1281,8),(0,690,1279,10),(-1,704,1277,9.5),(2,718,1276,6),(9,735,1277,0))],6);P.append(p)
    p=Part('fern',kind='card');frond(p,(845,529),(801,474),6,27,5,-50,-14);frond(p,(826,536),(746,513),7,25,5,-56,-16);P.append(p)
    return P
def coords(p,n):
    v=np.array(p.v);q=np.c_[v[:,0]+CX,v[:,1]] if n=='front' else np.c_[BX-v[:,0],v[:,1]] if n=='back' else np.array(p.sc,float)
    return (q-VO[n])*K
REAL=False      # check.py: count the parts whose drawing in that view is only a grey hint
def inview(p,n):
    nm=p.name
    if n=='side':return nm[-2:]!='_L'
    if n=='sideL':return nm[-2:]!='_R' and nm!='fern'
    if REAL:return True
    return not(nm[:4]=='hind' or nm=='tail') if n=='front' else not(nm[:4]=='fore' or nm in('head','jaw','nose','rope','knots','fangs'))
def sil(P,n):
    r=np.zeros(MASK[n].shape,np.uint8)
    for p in P:
        if inview(p,n):
            q=coords(p,n)
            for f in p.f:cv2.fillPoly(r,[np.round(q[list(f)]*16).astype(np.int32)],1,shift=4)
    return r>0
def cont(m):
    m=np.pad(m,3).astype(np.uint8);d=cv2.distanceTransform(m,2,5)+cv2.distanceTransform(1-m,2,5);return np.argwhere((d<=1.01)&(m>0))[:,::-1]-3.0
def snap(P,iters=5,lim=9):
    """pull silhouette vertices onto the painted outline"""
    from scipy.spatial import cKDTree
    for it in range(iters):
        mv={}
        for n in DRAWN:
            tgt=cont(MASK[n]);tt=cKDTree(tgt);src=cKDTree(cont(sil(P,n)))
            for p in P:
                if not inview(p,n) or p.name in('maw','jaw','tongue','teeth','teethlow','nose','rope','knots','fangs','fern') or 'claw' in p.name:continue
                for i,q in enumerate(coords(p,n)):
                    if src.query(q)[0]>2 or (p.name=='body' and n!='side'):continue
                    dist,j=tt.query(q);dl=(tgt[j]-q)/K
                    if dist<lim:mv.setdefault((id(p),i),[]).append((n,dl))
        for p in P:
            arm=False
            for i in range(len(p.v)):
                m=mv.get((id(p),i))
                if not m:continue
                x,y,d=p.v[i];sx,sy=p.sc[i];fb=[(dl[0]*(1 if n=='front' else -1),dl[1]) for n,dl in m if n!='side'];sd=[dl for n,dl in m if n=='side']
                if fb:a=np.mean(fb,0)*.6;x+=a[0];y+=a[1]
                if sd:
                    d+=sd[0][0]*.6;sx+=sd[0][0]*.6
                    if arm:sy+=sd[0][1]*.6
                    elif not fb:y+=sd[0][1]*.4
                p.v[i]=(x,y,d);p.sc[i]=(sx,sy) if arm else (SX+d,y)
    return P
def build():
    P=build0();M={}
    for p in P:      # mirror partners, taken before snapping
        if p.name[-2:] in('_L','_R') or p.name=='fern':continue
        v=np.array(p.v);M[p.name]=[int(np.argmin(((v*(-1,1,1)-q)**2).sum(1))) for q in v]
    snap(P);N={p.name:p for p in P}
    for p in P:
        if p.name in M:v=np.array(p.v);w=v[M[p.name]]*(-1,1,1);p.v=[tuple(q) for q in (v+w)/2]
        if p.name[-2:]=='_L':p.v=[(-x,y,d) for x,y,d in N[p.name[:-1]+'R'].v]
        p.sc=[(SX+d,y) for x,y,d in p.v]
    return P
