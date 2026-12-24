"""builds every model of the deer-skull deity: python3 src/build.py"""
import math,subprocess,pickle,tempfile,shutil,sys,os,json
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake
from mathutils import Vector,Quaternion
# scale: 220cm from the skull top (1H, y 337.5) to the ground (8H, y 1019.5)
OUT=os.path.abspath(geo.ROOT);SC=2.2/682.;SIZE=int(os.environ.get('SIZE',2048));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(1019.5-y)*SC))
P=geo.build();PL=geo.build_tiny()
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
# ---------------------------------------------------------------- mesh
def mesh(P,NAME):
    bm=bmesh.new();lp=bm.faces.layers.int.new('part');lv=bm.verts.layers.int.new('src');lo=bm.faces.layers.int.new('order');k=0
    for pi,p in enumerate(P):
        vs=[];fs=[]
        for i,v in enumerate(p.v):b=bm.verts.new(W(*v));b[lv]=i;vs.append(b)
        for f in p.f:
            for t in bake.tris(f):
                a=np.array([p.v[i] for i in t]);k+=1
                if np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))<1e-3:continue
                n=bm.faces.new([vs[i] for i in t]);n[lp]=pi;n[lo]=k-1;fs.append(n)
        if p.kind in('front','lining','shell','cap'):
            for f in fs:
                f.normal_update();c=f.calc_center_median();cap=W(math.copysign(72,c.x),505,-28) if p.kind=='cap' else None;want=Vector((c.x,c.y,0)) if p.kind=='shell' else Vector((c.x*.6,-1 if p.kind=='front' else 1,0)) if p.kind=='front' else Vector((-c.x*.6,1,0))
                if cap is not None:want=c-cap
                if f.normal.dot(want)<0:f.normal_flip()
            if p.kind in('shell','cap') and '280' not in NAME:   # the tiny version uses a two-sided material instead
                for f in bmesh.ops.duplicate(bm,geom=fs+vs)['geom']:
                    if isinstance(f,bmesh.types.BMFace):f.normal_flip()
        else:
            bmesh.ops.recalc_face_normals(bm,faces=fs);left=set(fs)
            while left:      # every connected piece decides for itself which way is out
                st=[left.pop()];c=list(st)
                while st:
                    for e in st.pop().edges:
                        for g in e.link_faces:
                            if g in left:left.remove(g);st.append(g);c.append(g)
                cen=sum((f.calc_center_median()*f.calc_area() for f in c),Vector())/sum(f.calc_area() for f in c)
                if sum((f.calc_center_median()-cen).dot(f.normal)*f.calc_area() for f in c)<0:
                    for f in c:f.normal_flip()
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    me=bpy.data.meshes.new(NAME);bm.to_mesh(me);bm.free();ob=bpy.data.objects.new(NAME,me);sc.collection.objects.link(ob);print('TRIS',NAME,len(me.polygons));return ob,me
def make(P,NAME,size):
    ob,me=mesh(P,NAME);bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(angle_limit=np.deg2rad(60),island_margin=.002);bpy.ops.uv.average_islands_scale();bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];sf={'face':2.6,'ear':2,'skull':1.9,'buckle':1.7,'halo':.9,'charm_L':.8,'charm_R':.8,'antler_L':.85,'antler_R':.85,'torso':1.15,'mane':1.05,'tab':1.3,'brooch_L':1.3,'brooch_R':1.3}
    for f in me.polygons:
        for l in f.loop_indices:uv[l].uv*=sf.get(P[part[f.index]].name,1.)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.select_all(action='SELECT');bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.0025,shape_method='CONCAVE');bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];srcv=[a.value for a in me.attributes['src'].data];TR=[]
    for f in me.polygons:
        n=np.array(f.normal);N=np.array([np.array(me.vertices[i].normal)*.5+n*.5 for i in f.vertices]);TR.append((part[f.index],[srcv[i] for i in f.vertices],np.array([uv[l].uv for l in f.loop_indices]),np.c_[N[:,0],N[:,2],-N[:,1]]))
    d=tempfile.mkdtemp();pickle.dump((P,TR,size),open(d+'/j','wb'));H=os.path.dirname(os.path.abspath(__file__));pr=subprocess.Popen([sys.executable,H+'/bake.py',d+'/j',d+'/t.npy'],cwd=H)
    def wait():
        if pr.wait():raise SystemExit('bake failed: '+NAME)
        t=np.load(d+'/t.npy');shutil.rmtree(d);return t
    return ob,me,wait
def mat(name,img,nearest=False):
    m=bpy.data.materials.new(name);m.use_nodes=True;m.use_backface_culling=True;t=m.node_tree;t.nodes.clear()
    o=t.nodes.new('ShaderNodeOutputMaterial');e=t.nodes.new('ShaderNodeBackground')
    if isinstance(img,str):
        i=t.nodes.new('ShaderNodeTexImage');i.image=bpy.data.images.load(OUT+'/textures/'+img);i.interpolation='Closest' if nearest else 'Linear';t.links.new(i.outputs[0],e.inputs[0])
    else:e.inputs[0].default_value=(*img,1)
    t.links.new(e.outputs[0],o.inputs[0]);return m
ob,me,hi=make(P,'Deity',SIZE)
# ~280 tri version, 32x32 texture: one flat texel per triangle, plus a 16x16 pixel face
low,lme=mesh(PL,'Deity_280');cols=bake.flat(PL);T16=np.zeros((32,32,3),np.uint8);T16[:]=(60,80,110);fa=cv2.imread(geo.S+'front.png');fb=[geo.CX-33,340,geo.CX+39,456];px_=lambda x,y:(int((x-geo.VO['front'][0])*geo.K),int((y-geo.VO['front'][1])*geo.K));a_,b_=px_(*fb[:2]),px_(*fb[2:]);T16[16:,16:]=cv2.resize(fa[a_[1]:b_[1],a_[0]:b_[0]],(16,16),interpolation=cv2.INTER_AREA);l=lme.uv_layers.new(name='UVMap')
assert len(cols)<=512
for f in lme.polygons:
    k=lme.attributes['order'].data[f.index].value;r_,c_=(k//32,k%32) if k<512 else (16+(k-512)//16,(k-512)%16);T16[r_,c_]=cols[k];face=PL[lme.attributes['part'].data[f.index].value].name in('face','skull') and abs(f.normal.y)>.35 and min(-lme.vertices[i].co.y/SC for i in f.vertices)>25
    for li in f.loop_indices:
        v=lme.vertices[lme.loops[li].vertex_index].co;px,py=v.x/SC+geo.CX,1019.5-v.z/SC
        l.data[li].uv=((16.02+15.96*np.clip((px-fb[0])/(fb[2]-fb[0]),0,1))/32,1-(16.02+15.96*np.clip((py-fb[1])/(fb[3]-fb[1]),0,1))/32) if face else ((c_+.5)/32,1-(r_+.5)/32)
cv2.imwrite(OUT+'/textures/deity_32.png',T16);lme.materials.append(mat('Deity_280_Mat','deity_32.png',True));lme.materials[0].use_backface_culling=False
cv2.imwrite(OUT+'/textures/deity_2048.png',hi().astype(np.uint8));me.materials.append(mat('Deity_Mat','deity_2048.png'))
# ---------------------------------------------------------------- rig (bone names match Brida's, so clips can be shared)
arm=bpy.data.armatures.new('Deity_Rig');ro=bpy.data.objects.new('Deity_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
B=[('Hips',None,(0,650,6),(0,606,8)),('Spine','Hips',(0,606,8),(0,545,2)),('Chest','Spine',(0,545,2),(0,455,-14)),('Neck','Chest',(0,455,-14),(0,415,2)),('Head','Neck',(0,415,2),(0,331,6))]
for s,k in((1,'Left'),(-1,'Right')):
    B+=[(k+'Shoulder','Chest',(s*24,470,-20),(s*92,488,-25)),(k+'UpperArm',k+'Shoulder',(s*92,488,-25),(s*168,562,-31)),(k+'LowerArm',k+'UpperArm',(s*168,562,-31),(s*240,621,-13)),(k+'Hand',k+'LowerArm',(s*240,621,-13),(s*271,653,4)),(k+'Fingers',k+'Hand',(s*271,653,4),(s*284,700,6))]
B+=[('LeftUpperLeg','Hips',(50,668,8),(68,842,22)),('LeftLowerLeg','LeftUpperLeg',(68,842,22),(63,902,-44)),('LeftFoot','LeftLowerLeg',(63,902,-44),(74,990,-14)),('LeftToes','LeftFoot',(74,990,-14),(80,1012,28)),
    ('RightUpperLeg','Hips',(-50,668,8),(-62,834,-2)),('RightLowerLeg','RightUpperLeg',(-62,834,-2),(-70,962,-22)),('RightFoot','RightLowerLeg',(-70,962,-22),(-80,1006,24)),('RightToes','RightFoot',(-80,1006,24),(-86,1011,48))]
for n,p,h,t in B:
    b=arm.edit_bones.new(n);b.head=W(*h);b.tail=W(*t)
    if p:b.parent=arm.edit_bones[p];b.use_connect=(arm.edit_bones[p].tail-b.head).length<1e-6
bpy.ops.object.mode_set(mode='OBJECT')
sm=lambda v,a,b:float(np.clip((v-a)/(b-a),0,1)**2*(3-2*np.clip((v-a)/(b-a),0,1)))
def chain(v,st):  # st: [(bone, blend start, blend end)...]
    w={st[0][0]:1.}
    for n,a,b in st[1:]:
        k=sm(v,a,b);w={q:z*(1-k) for q,z in w.items()};w[n]=k
    return w
def weights(name,x,y,d):
    side='Left' if x>0 else 'Right';ax=abs(x);k_=name.split('_')[0]
    if name[-2:] in('_L','_R'):side='Left' if name[-1]=='L' else 'Right'
    if k_ in('halo','antler','charm','skull','face','ear'):return {'Head':1}
    if k_=='mane':return chain(-y,[('Chest',0,0),('Neck',-462,-418),('Head',-412,-372)])
    if k_=='torso':
        w=chain(-y,[('Hips',0,0),('Spine',-618,-588),('Chest',-562,-520)]);k=sm(ax,48,84)*.45*(1-sm(y,495,535));w={a:b*(1-k) for a,b in w.items()};w[side+'Shoulder']=k;return w
    if k_=='brooch':return {'Chest':1}
    if k_=='capelet':k=sm(ax,58,130);return {'Chest':1-.75*k,side+'Shoulder':.75*k}
    if k_ in('pauldron','furpad'):k=sm(ax,62,140);return {'Chest':.45*(1-k),side+'Shoulder':.55,side+'UpperArm':.45*k}
    if k_ in('arm','bracer','hand'):
        t=(ax-92)*.735+(y-488)*.678
        if k_=='hand' and d>12 and ax<253 and y>640:return {side+'Hand':1}
        return chain(t,[(side+'Shoulder',0,0),(side+'UpperArm',-26,22),(side+'LowerArm',88,122),(side+'Hand',190,212),(side+'Fingers',244,262)])
    if k_=='stole':
        w=chain(y,[('Chest',0,0),('Spine',535,585),('Hips',585,640)]);k=.3*sm(y,640,760);w={a:b*(1-k) for a,b in w.items()};w[side+'UpperLeg']=k;return w
    if k_ in('skirt','underskirt','furskirt','tabard','tab','pouch'):f=k_ in('tabard','tab');k=(.8 if f else .9)*sm(y,655,800);l=sm(x,*((-60,60) if f else (-34,34)));return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if k_ in('belt','buckle'):return {'Hips':1}
    if name=='leg_L':return chain(y+.25*d*(sm(y,790,840)-sm(y,930,960)),[('Hips',0,0),(side+'UpperLeg',655,745),(side+'LowerLeg',838,868),(side+'Foot',888,914),(side+'Toes',976,998)])
    if name=='leg_R':return chain(y,[('Hips',0,0),(side+'UpperLeg',655,745),(side+'LowerLeg',816,852)])
    if k_=='hoof':return {side+'Toes':1}
    if k_=='foot':
        if y<966 and d<2:return {side+'LowerLeg':.7,side+'Foot':.3}
        return chain(d,[(side+'Foot',0,0),(side+'Toes',20,34)])
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,1019.5-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in weights(P[vp[v.index]].name,x,y,d).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='Deity_Outline';sc.collection.objects.link(ol)
nr=[v.normal.copy() for v in ol.data.vertices]
hide={v for f in ol.data.polygons for v in f.vertices if ol.data.attributes['src'].data[v].value in getattr(P[ol.data.attributes['part'].data[f.index].value],'noline',())}      # no ink where the muzzle grows out of the skull
for v,n in zip(ol.data.vertices,nr):v.co+=n*SC*(-1.5 if v.index in hide else 1.)
skipp={'underskirt'};b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part']
bmesh.ops.delete(b2,geom=[f for f in b2.faces if P[f[l_]].name in skipp],context='FACES')
bmesh.ops.delete(b2,geom=[v for v in b2.verts if not v.link_faces],context='VERTS')
for f in b2.faces:f.normal_flip()
b2.to_mesh(ol.data);ol.data.materials.clear();ol.data.materials.append(mat('Outline_Mat',(.008,.006,.006)))
for o in(ob,low,ol):
    skin(o,PL if o is low else P)
    for p in o.data.polygons:p.use_smooth=False
    for a in('part','src','order'):o.data.attributes.remove(o.data.attributes[a])
# ---------------------------------------------------------------- animation (30fps)
sc.render.fps=30;ro.animation_data_create()
def setq(n,axis_deg):
    pb=ro.pose.bones[n];r=pb.bone.matrix_local.to_quaternion();q=Quaternion()
    for ax,a in axis_deg:q=Quaternion(ax,np.deg2rad(a))@q
    pb.rotation_mode='QUATERNION';pb.rotation_quaternion=r.inverted()@q@r
X,Y,Z=(1,0,0),(0,1,0),(0,0,1)
def action(name,L,fn,step=2):
    a=bpy.data.actions.new(name);a.use_fake_user=True;ro.animation_data.action=a
    for f in range(0,L+1,step):
        for pb in ro.pose.bones:pb.rotation_mode='QUATERNION';pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
        fn(2*np.pi*f/L)
        for pb in ro.pose.bones:pb.keyframe_insert('rotation_quaternion',frame=f)
        ro.pose.bones['Hips'].keyframe_insert('location',frame=f)
    t=ro.animation_data.nla_tracks.new();t.name=name;t.strips.new(name,0,a);ro.animation_data.action=None;t.mute=True
def hipz(z):
    b=ro.pose.bones['Hips'];b.location=b.bone.matrix_local.to_quaternion().inverted()@Vector((0,0,z))
def armsdown(k=1,extra=(0,0),fl=(8,8)):
    for s,n,e,l in((1,'Left',extra[0],fl[0]),(-1,'Right',extra[1],fl[1])):
        setq(n+'UpperArm',[(Y,s*30*k),(X,e)]);setq(n+'LowerArm',[(Y,s*8*k),(X,-l)]);setq(n+'Hand',[(Y,s*4)])
def idle(t):
    b=np.sin(t);setq('Spine',[(X,.6*b)]);setq('Chest',[(X,-1.2*b)]);setq('Head',[(X,.9*b),(Z,1.5*np.sin(t+1))]);armsdown(1,(-1*b,-1*b),(9+b,9+b));hipz(-.0015+.0015*b)
def gait(A,Kn,Ar,El,lean,bob):
    def fn(t):
        for n,ph in(('Left',0),('Right',np.pi)):
            s=np.sin(t+ph);kn=Kn*max(0,np.cos(t+ph))**1.3+4;setq(n+'UpperLeg',[(X,-A*s-A*.12)]);setq(n+'LowerLeg',[(X,kn)])
            setq(n+'Foot',[(X,-kn*.25-8*max(0,s)+14*max(0,-s))]);setq(n+'Toes',[(X,-14*max(0,-s))])
        s=np.sin(t);armsdown(1,(Ar*s,-Ar*s),(El-6*s,El+6*s));setq('Hips',[(Z,-5*s),(X,lean*.3)]);setq('Spine',[(Z,5*s),(X,lean*.7)]);setq('Chest',[(Z,4*s)]);setq('Head',[(Z,-4*s),(X,-lean*.8)])
        hipz(-bob+bob*np.cos(2*t))
    return fn
action('Idle',60,idle,4);action('Walk',30,gait(21,38,17,14,2,.010));action('Run',20,gait(31,80,32,62,9,.020))
for pb in ro.pose.bones:pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
# ---------------------------------------------------------------- props (UVs are sheet coordinates)
def prop(name,F3,img,box,scale,mname):
    """F3: list of (polygon points, polygon sheet uv)"""
    a=cv2.imread(geo.S+img,-1);b_=a[...,:3].astype(np.float32);m_=a[...,3]>0;V_=b_.max(-1);st=V_-b_.min(-1)
    if name=='Keys':t=np.hstack([bake.fill(b_,m_&(V_>95)&(st>45)),bake.fill(b_,m_&(V_>95)&(V_<205)&(st<22))]);box=(box[0],box[1],2*box[2]-box[0],box[3])   # left half brass, right half steel
    else:t=bake.fill(b_,bake.nd.binary_erosion(m_,iterations=3))
    cv2.imwrite(OUT+f'/textures/{mname}.png',cv2.resize(t,(512,512),interpolation=cv2.INTER_AREA));bm=bmesh.new();l=bm.loops.layers.uv.new('UVMap')
    for pts,uv in F3:
        f=bm.faces.new([bm.verts.new(Vector(q)*scale) for q in pts])
        for lo_,q in zip(f.loops,uv):lo_[l].uv=((q[0]-box[0])/(box[2]-box[0]),1-(q[1]-box[1])/(box[3]-box[1]))
    bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bmesh.ops.triangulate(bm,faces=bm.faces);m=bpy.data.meshes.new(name);bm.to_mesh(m);bm.free()
    m.materials.append(mat(name+'_Mat',mname+'.png'));o=bpy.data.objects.new(name,m);sc.collection.objects.link(o);print('TRIS',name,len(m.polygons));return o
def extrude(F,o,q,y0,y1,X0,Z0,pull=.15):
    """closed slab from a sheet polygon"""
    c=np.mean(q,0);u=[tuple(np.array(p)*(1-pull)+c*pull+np.array((o or 0,0))) for p in q];n=len(q);f=[(x-X0,y0,Z0-y) for x,y in q];g=[(x-X0,y1,Z0-y) for x,y in q];F+=[(f,u),(g[::-1],u[::-1])]
    for i in range(n):j=(i+1)%n;F.append(([f[j],f[i],g[i],g[j]],[u[j],u[i],u[i],u[j]]))
F=[];OX,OY=1154.,1017.;TH=np.arctan2(108,179);cs,sn=np.cos(TH),np.sin(TH)      # antler staff: built on the drawing, then stood upright
def q3(x,y,z):x,u=x-OX,OY-y;return (x*cs-u*sn,z,x*sn+u*cs)
def limb(path,n=6,flat=1.):
    rs=[]
    for i,(x,y,r) in enumerate(path):
        a,b=path[max(i-1,0)],path[min(i+1,len(path)-1)];t=np.array((b[0]-a[0],b[1]-a[1]),float);t/=np.hypot(*t);nv=np.array((-t[1],t[0]))
        rs.append([((x+nv[0]*r*np.cos(w),y+nv[1]*r*np.cos(w)),r*flat*np.sin(w)) for w in np.arange(n)*2*np.pi/n] if r else [((x,y),0)])
    for a,b in zip(rs,rs[1:]):
        for i in range(n):
            j=(i+1)%n;q=[a[i],a[j],b[0]] if len(b)==1 else [a[0],b[j],b[i]] if len(a)==1 else [a[i],a[j],b[j],b[i]];F.append(([q3(*p,z) for p,z in q],[tuple(p) for p,z in q]))
    for r in(rs[0],rs[-1]):
        if len(r)>1:F.append(([q3(*p,z) for p,z in r],[tuple(p) for p,z in r]))
def plate(q,z0,z1,pull=.12):
    c=np.mean(q,0);u=[tuple(np.array(p)*(1-pull)+c*pull) for p in q];m=len(q)
    for z in(z0,z1):F.append(([q3(*p,z) for p in q],u))
    for i in range(m):j=(i+1)%m;F.append(([q3(*q[i],z0),q3(*q[j],z0),q3(*q[j],z1),q3(*q[i],z1)],[u[i],u[j],u[j],u[i]]))
limb([(1154,1017,0),(1160.7,1006,8.5),(1165.5,998,6),(1168,994,7.5),(1172,987,6.5)]);limb([(1171,989,5.3),(1258,846,5.8)]);limb([(1231,891,7.5),(1238,880,7.5)]);limb([(1252,855,8),(1256,846,9),(1261,838,8),(1268,828,11),(1272,818,9)],8)
limb([(1268,826,9),(1275,808,9),(1275,792,7),(1270,778,6.5),(1274,764,5.5),(1291,750,0)]);limb([(1270,784,5.5),(1261,779,4.5),(1259,765,0)]);limb([(1270,814,5),(1259,809,5),(1255,797,0)])
limb([(1272,820,9),(1286,812,9),(1305,811,8.5),(1322,802,8),(1334,784,7),(1339,768,5.5),(1336,753,4),(1326,740,0)]);limb([(1334,783,5.5),(1346,777,4.5),(1353,766,0)]);limb([(1322,806,5.5),(1338,811,4.5),(1349,799,0)]);limb([(1298,814,6),(1310,828,4),(1323,826.5,0)])
A=np.linspace(np.deg2rad(38),np.deg2rad(322),11);out=[(1301+15*np.cos(a),780-15*np.sin(a)) for a in A];inn=[(1304.5+10.2*np.cos(a*.985+.02),780-10.2*np.sin(a*.985+.02)) for a in A]
for i in range(10):plate([out[i],out[i+1],inn[i+1],inn[i]],-2.2,2.2,.2)
for a_,b_ in(((1286,771),(1281,769)),((1297,764),(1295,759)),((1309,766),(1313,757)),((1290,793),(1287,803)),((1286,784),(1284.5,787))):
    a_=np.array(a_,float);b_=np.array(b_,float);t=(b_-a_)/np.linalg.norm(b_-a_);w=np.array((-t[1],t[0]))*2;F.append(([q3(*(a_+w),0),q3(*(a_-w),1.2),q3(*b_,0)],[(1291,775)]*3));F.append(([q3(*(a_-w),-1.2),q3(*(a_+w),0),q3(*b_,0)],[(1291,775)]*3));F.append(([q3(*(a_-w),1.2),q3(*(a_-w),-1.2),q3(*b_,0)],[(1291,775)]*3))
N0=len(F);limb([(1284,806,1.5),(1284,853,1.5)],4);plate([(1284,853),(1291,858),(1291,880),(1284,888.5),(1277,880),(1277,858)],-3,3)
hx,_,hz=q3(1284,818,0)      # the charm hangs plumb once the staff stands upright
for i in range(N0,len(F)):F[i]=([(hx+15+(p[0]-hx)*cs+(p[2]-hz)*sn,p[1],hz-(p[0]-hx)*sn+(p[2]-hz)*cs) for p in F[i][0]],F[i][1])
staff=prop('AntlerStaff',F,'staff.png',(1142,734,1360,1024),2.0/337.,'staff')
# ---------------------------------------------------------------- export
def to_pbr(m):
    t=m.node_tree;im=next((n for n in t.nodes if n.type=='TEX_IMAGE'),None);bg=next((n for n in t.nodes if n.type=='BACKGROUND'),None)
    if not bg:return
    p=t.nodes.new('ShaderNodeBsdfPrincipled');p.inputs['Roughness'].default_value=1
    if im:t.links.new(im.outputs[0],p.inputs['Base Color'])
    else:p.inputs['Base Color'].default_value=bg.inputs[0].default_value
    t.links.new(p.outputs[0],next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').inputs[0]);t.nodes.remove(bg)
def export(objs,name,anim=True,fbx=True,glb=True):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:o.select_set(True)
    bpy.context.view_layer.objects.active=objs[0]
    if glb:bpy.ops.export_scene.gltf(filepath=f'{OUT}/{name}.glb',export_format='GLB',use_selection=True,export_animations=anim,export_animation_mode='NLA_TRACKS',export_yup=True,export_rest_position_armature=True)
    if fbx:
        for m in {m for o in objs if o.type=='MESH' for m in o.data.materials}:to_pbr(m)
        for t in (ro.animation_data.nla_tracks if anim else []):t.mute=False
        bpy.ops.export_scene.fbx(filepath=f'{OUT}/{name}.fbx',use_selection=True,add_leaf_bones=False,path_mode='COPY',embed_textures=True,bake_anim=anim,bake_anim_use_nla_strips=True,bake_anim_use_all_actions=False,mesh_smooth_type='FACE',apply_scale_options='FBX_SCALE_UNITS')
        for t in (ro.animation_data.nla_tracks if anim else []):t.mute=True
J=[([ro,ob],'deity',True),([ro,ob,ol],'deity_outline',True),([ro,low],'deity_280tris',True),([staff],'staff',False)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/deity.blend')
