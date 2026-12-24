"""builds every model of the desert bandit: python3 src/build.py"""
import math,subprocess,pickle,tempfile,shutil,sys,os,json
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake
from mathutils import Vector,Quaternion
OUT=os.path.abspath(geo.ROOT);SC=1.75/789.;SIZE=int(os.environ.get('SIZE',2048));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(1019-y)*SC))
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
                f.normal_update();c=f.calc_center_median();cap=W(math.copysign(88,c.x),445,-16) if p.kind=='cap' else None;want=Vector((c.x,c.y,0)) if p.kind=='shell' else Vector((c.x*.6,-1 if p.kind=='front' else 1,0)) if p.kind=='front' else Vector((-c.x*.6,1,0))
                if cap is not None:want=c-cap
                if f.normal.dot(want)<0:f.normal_flip()
            if p.kind=='shell' or (p.kind=='cap' and '170' not in NAME):
                for f in bmesh.ops.duplicate(bm,geom=fs+vs)['geom']:
                    if isinstance(f,bmesh.types.BMFace):f.normal_flip()
        else:
            bmesh.ops.recalc_face_normals(bm,faces=fs);cen=sum((f.calc_center_median()*f.calc_area() for f in fs),Vector())/sum(f.calc_area() for f in fs)
            if sum((f.calc_center_median()-cen).dot(f.normal)*f.calc_area() for f in fs)<0:
                for f in fs:f.normal_flip()
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    me=bpy.data.meshes.new(NAME);bm.to_mesh(me);bm.free();ob=bpy.data.objects.new(NAME,me);sc.collection.objects.link(ob);print('TRIS',NAME,len(me.polygons));return ob,me
def make(P,NAME,size):
    ob,me=mesh(P,NAME);bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(angle_limit=np.deg2rad(60),island_margin=.002);bpy.ops.uv.average_islands_scale();bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];sf={'head':2.4,'turban':1.3,'pelvis':.2,'neck':.8,'brooch':1.5,'panel':1.1}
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
ob,me,hi=make(P,'Bandit',SIZE)
# ~120 tri version, 32x32 texture: one flat texel per triangle, plus a 16x16 pixel face on the front head quad
low,lme=mesh(PL,'Bandit_170');cols=bake.flat(PL);T16=np.zeros((32,32,3),np.uint8);T16[:]=(60,80,110);fa=bake.shade(cv2.imread(geo.S+'front.png').astype(np.float32),'front');fb=[geo.CX-34,290,geo.CX+34,346];T16[16:,16:]=cv2.resize(fa[int((fb[1]-222)*geo.K):int((fb[3]-222)*geo.K),int((fb[0]-155)*geo.K):int((fb[2]-155)*geo.K)],(16,16),interpolation=cv2.INTER_AREA);l=lme.uv_layers.new(name='UVMap')
for f in lme.polygons:
    k=lme.attributes['order'].data[f.index].value;T16[k//32,k%32]=cols[k];face=PL[lme.attributes['part'].data[f.index].value].name=='head' and f.normal.y<-.95 and all(1019-lme.vertices[i].co.z/SC<350 for i in f.vertices)
    for li in f.loop_indices:
        v=lme.vertices[lme.loops[li].vertex_index].co;px,py=v.x/SC+geo.CX,1019-v.z/SC
        l.data[li].uv=((16.02+15.96*np.clip((px-fb[0])/(fb[2]-fb[0]),0,1))/32,1-(16.02+15.96*np.clip((py-fb[1])/(fb[3]-fb[1]),0,1))/32) if face else ((k%32+.5)/32,1-(k//32+.5)/32)
cv2.imwrite(OUT+'/textures/bandit_32.png',T16);lme.materials.append(mat('Bandit_170_Mat','bandit_32.png',True))
cv2.imwrite(OUT+'/textures/bandit_2048.png',hi().astype(np.uint8));me.materials.append(mat('Bandit_Mat','bandit_2048.png'))
# ---------------------------------------------------------------- rig (bone names match Brida's, so clips can be shared)
arm=bpy.data.armatures.new('Bandit_Rig');ro=bpy.data.objects.new('Bandit_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
B=[('Hips',None,(0,612,4),(0,570,6)),('Spine','Hips',(0,570,6),(0,492,4)),('Chest','Spine',(0,492,4),(0,378,-6)),('Neck','Chest',(0,378,-6),(0,342,0)),('Head','Neck',(0,342,0),(0,230,-4))]
for s,k in((1,'Left'),(-1,'Right')):
    B+=[(k+'Shoulder','Chest',(s*22,396,-10),(s*90,426,-19)),(k+'UpperArm',k+'Shoulder',(s*90,426,-19),(s*186,498,-24)),(k+'LowerArm',k+'UpperArm',(s*186,498,-24),(s*274,569,-7)),(k+'Hand',k+'LowerArm',(s*274,569,-7),(s*314,601,2)),(k+'Fingers',k+'Hand',(s*314,601,2),(s*333,643,4)),
        (k+'UpperLeg','Hips',(s*46,622,4),(s*67,838,-12)),(k+'LowerLeg',k+'UpperLeg',(s*67,838,-12),(s*76,968,-22)),(k+'Foot',k+'LowerLeg',(s*76,968,-22),(s*88,1006,34)),(k+'Toes',k+'Foot',(s*88,1006,34),(s*96,1009,71))]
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
    if k_ in('head','turban'):return {'Head':1}
    if k_=='neck':return chain(-y,[('Chest',0,0),('Neck',-392,-368),('Head',-358,-338)])
    if k_ in('scarf','brooch'):return chain(-y,[('Chest',0,0),('Neck',-385,-350)]) if ax<60 else {'Chest':1}
    if k_=='tail':return chain(y,[('Head',0,0),('Neck',322,350),('Chest',352,400)])
    if k_ in('torso','baldric'):
        w=chain(-y,[('Hips',0,0),('Spine',-585,-552),('Chest',-515,-475)]);k=sm(ax,45,85)*.45*(1-sm(y,410,460))*(k_=='torso');w={a:b*(1-k) for a,b in w.items()};w[side+'Shoulder']=k;return w
    if k_=='pad':return {side+'Shoulder':.65,side+'UpperArm':.35*sm(ax,60,125),'Chest':.35*(1-sm(ax,60,125))}
    if k_ in('sleeve','bracer','arm'):
        s=(ax-90)*.79+(y-426)*.613
        if k_=='arm' and d>10 and ax<291 and y>575:return {side+'Hand':1}
        return chain(s,[(side+'Shoulder',0,0),(side+'UpperArm',-28,20),(side+'LowerArm',104,136),(side+'Hand',214,236),(side+'Fingers',270,290)])
    if k_ in('coat','panel','under','knot','pouch'):k=.93*sm(y,604,770);l=sm(x,-30,30);return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if k_ in('belt','pelvis'):return {'Hips':1}
    if k_=='leg':return chain(y,[('Hips',0,0),(side+'UpperLeg',600,690),(side+'LowerLeg',818,856)])
    if k_ in('fold','wrap'):return {side+'LowerLeg':1}
    if k_=='boot':
        if y<972 and d<14:return {side+'LowerLeg':.7,side+'Foot':.3}
        return chain(d,[(side+'Foot',0,0),(side+'Toes',28,48)])
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,1019-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in weights(P[vp[v.index]].name,x,y,d).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='Bandit_Outline';sc.collection.objects.link(ol)
nr=[v.normal.copy() for v in ol.data.vertices]
for v,n in zip(ol.data.vertices,nr):v.co+=n*SC*1.25
skipp={'neck','pelvis','panel','under_L','under_R','coat_'};b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part']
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
    cv2.imwrite(OUT+f'/textures/{mname}.png',cv2.resize(t,(256,256),interpolation=cv2.INTER_AREA));bm=bmesh.new();l=bm.loops.layers.uv.new('UVMap')
    for pts,uv in F3:
        f=bm.faces.new([bm.verts.new(Vector(q)*scale) for q in pts])
        for lo_,q in zip(f.loops,uv):lo_[l].uv=((q[0]-box[0])/(box[2]-box[0]),1-(q[1]-box[1])/(box[3]-box[1]))
    bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bmesh.ops.triangulate(bm,faces=bm.faces);m=bpy.data.meshes.new(name);bm.to_mesh(m);bm.free()
    m.materials.append(mat(name+'_Mat',mname+'.png'));o=bpy.data.objects.new(name,m);sc.collection.objects.link(o);print('TRIS',name,len(m.polygons));return o
def extrude(F,o,q,y0,y1,X0,Z0,pull=.15):
    """closed slab from a sheet polygon"""
    c=np.mean(q,0);u=[tuple(np.array(p)*(1-pull)+c*pull+np.array((o or 0,0))) for p in q];n=len(q);f=[(x-X0,y0,Z0-y) for x,y in q];g=[(x-X0,y1,Z0-y) for x,y in q];F+=[(f,u),(g[::-1],u[::-1])]
    for i in range(n):j=(i+1)%n;F.append(([f[j],f[i],g[i],g[j]],[u[j],u[i],u[i],u[j]]))
F=[]   # belt pouch
extrude(F,None,[(1227,914),(1262,916),(1284,918),(1290,972),(1286,989),(1262,998),(1220,990),(1212,971),(1220,941)],-12,12,1250,998,.12)
extrude(F,None,[(1227,912),(1238,910),(1260,916),(1280,918),(1270,947),(1252,952),(1236,949),(1219,938)],-16,-12.2,1250,998,.05)
extrude(F,None,[(1239,937),(1249,939),(1245,964),(1238,970),(1232,966)],-19,-16.2,1250,998,.15)
bag=prop('BanditPouch',F,'pouch.png',(1203,900,1298,1005),.17/88,'pouch')
F=[];ou=[(1331,929),(1315,936),(1306,962),(1317,990),(1343,998.5),(1368,990),(1379,962),(1370,938),(1355,929)];n=len(ou);cc=np.array((1343,962.));q3=lambda p,d:(p[0]-1343,d,998.5-p[1]);inn=[tuple(cc+(np.array(p)-cc)*.62) for p in ou];rim=[tuple(cc+(np.array(p)-cc)*.93) for p in ou]
for s_ in(-1,1):
    for i in range(n):
        j=(i+1)%n;F.append(([q3(ou[i],0),q3(ou[j],0),q3(inn[j],s_*15),q3(inn[i],s_*15)],[rim[i],rim[j],inn[j],inn[i]]));F.append(([q3(inn[i],s_*15),q3(inn[j],s_*15),q3((1346,959),s_*18)],[inn[i],inn[j],(1346,959)]))
pr_=[(11.5,932),(10.5,923),(11,917),(13,916.5),(13,909.5),(9.2,909),(9.2,900)];a8=[2*np.pi*i/8 for i in range(9)]
for (r0,y0),(r1,y1) in zip(pr_,pr_[1:]):
    for a,b in zip(a8,a8[1:]):
        pt=lambda r,y,t:(r*np.sin(t),-r*np.cos(t),998.5-y);uv_=lambda r,y,t:(1343+r*.85*np.sin(t),y);F.append(([pt(r0,y0,a),pt(r0,y0,b),pt(r1,y1,b),pt(r1,y1,a)],[uv_(r0,y0,a),uv_(r0,y0,b),uv_(r1,y1,b),uv_(r1,y1,a)]))
F.append(([(9.2*np.sin(t),-9.2*np.cos(t),98.5) for t in a8[:-1]],[(1343+6*np.sin(t),901) for t in a8[:-1]]))
ho=[(1349,922),(1368,915),(1378,928),(1370,941)];hi_=[(1349,927.5),(1367,919.5),(1374,928),(1366.5,938)]
for i in range(3):extrude(F,None,[ho[i],ho[i+1],hi_[i+1],hi_[i]],-3,3,1343,998.5,.2)
can=prop('Canteen',F,'canteen.png',(1299,890,1386,1005),.22/101,'canteen')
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
J=[([ro,ob],'bandit',True),([ro,ob,ol],'bandit_outline',True),([ro,low],'bandit_170tris',True),([bag],'pouch',False),([can],'canteen',False)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/bandit.blend')
