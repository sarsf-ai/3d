"""builds every model of Brida's father: python3 src/build.py"""
import subprocess,pickle,tempfile,shutil,sys,os,json
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake
from mathutils import Vector,Quaternion
OUT=os.path.abspath(geo.ROOT);SC=1.78/824.5;SIZE=int(os.environ.get('SIZE',2048));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(1031-y)*SC))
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
        if p.kind in('front','lining','shell'):
            for f in fs:
                f.normal_update();c=f.calc_center_median();want=Vector((c.x,c.y,0)) if p.kind=='shell' else Vector((c.x*.6,-1 if p.kind=='front' else 1,0)) if p.kind=='front' else Vector((-c.x*.6,1,0))
                if f.normal.dot(want)<0:f.normal_flip()
            if p.kind=='shell':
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
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];sf={'head':2.3,'lining':.25,'pelvis':.7,'keys':1.3,'buckle':1.4,'ear_L':1.3,'ear_R':1.3}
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
ob,me,hi=make(P,'Father',SIZE)
# ~120 tri version, 32x32 texture: one flat texel per triangle, plus a 16x16 pixel face on the front head quad
low,lme=mesh(PL,'Father_120');cols=bake.flat(PL);T16=np.zeros((32,32,3),np.uint8);T16[:]=(60,80,110);fa=cv2.imread(geo.S+'front.png');fb=[geo.CX-31,234,geo.CX+31,306];T16[16:,16:]=cv2.resize(fa[int((fb[1]-195)*geo.K):int((fb[3]-195)*geo.K),int((fb[0]-190)*geo.K):int((fb[2]-190)*geo.K)],(16,16),interpolation=cv2.INTER_AREA);l=lme.uv_layers.new(name='UVMap')
for f in lme.polygons:
    k=lme.attributes['order'].data[f.index].value;T16[k//32,k%32]=cols[k];face=PL[lme.attributes['part'].data[f.index].value].name=='head' and f.normal.y<-.95 and all(1031-lme.vertices[i].co.z/SC<310 for i in f.vertices)
    for li in f.loop_indices:
        v=lme.vertices[lme.loops[li].vertex_index].co;px,py=v.x/SC+geo.CX,1031-v.z/SC
        l.data[li].uv=((16.02+15.96*np.clip((px-fb[0])/(fb[2]-fb[0]),0,1))/32,1-(16.02+15.96*np.clip((py-fb[1])/(fb[3]-fb[1]),0,1))/32) if face else ((k%32+.5)/32,1-(k//32+.5)/32)
cv2.imwrite(OUT+'/textures/father_32.png',T16);lme.materials.append(mat('Father_120_Mat','father_32.png',True))
cv2.imwrite(OUT+'/textures/father_2048.png',hi().astype(np.uint8));me.materials.append(mat('Father_Mat','father_2048.png'))
# ---------------------------------------------------------------- rig (bone names match Brida's, so clips can be shared)
arm=bpy.data.armatures.new('Father_Rig');ro=bpy.data.objects.new('Father_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
B=[('Hips',None,(0,590,4),(0,548,8)),('Spine','Hips',(0,548,8),(0,470,4)),('Chest','Spine',(0,470,4),(0,356,-10)),('Neck','Chest',(0,356,-10),(0,318,0)),('Head','Neck',(0,318,0),(0,207,4))]
for s,k in((1,'Left'),(-1,'Right')):
    B+=[(k+'Shoulder','Chest',(s*20,372,-10),(s*78,393,-14)),(k+'UpperArm',k+'Shoulder',(s*78,393,-14),(s*168,462,-24)),(k+'LowerArm',k+'UpperArm',(s*168,462,-24),(s*255,530,0)),(k+'Hand',k+'LowerArm',(s*255,530,0),(s*292,555,12)),(k+'Fingers',k+'Hand',(s*292,555,12),(s*312,585,14)),
        (k+'UpperLeg','Hips',(s*46,606,2),(s*50,826,-6)),(k+'LowerLeg',k+'UpperLeg',(s*50,826,-6),(s*51,985,-20)),(k+'Foot',k+'LowerLeg',(s*51,985,-20),(s*57,1017,40)),(k+'Toes',k+'Foot',(s*57,1017,40),(s*62,1019,76))]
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
    if k_ in('head','ear'):return {'Head':1}
    if k_=='neck':return chain(-y,[('Chest',0,0),('Neck',-358,-342),('Head',-336,-314)])
    if k_=='collar':return {'Chest':.75,'Neck':.25}
    if k_=='torso':
        w=chain(-y,[('Hips',0,0),('Spine',-560,-530),('Chest',-495,-455)]);k=sm(ax,45,82)*.45*(1-sm(y,390,440));w={a:b*(1-k) for a,b in w.items()};w[side+'Shoulder']=k;return w
    if k_ in('sleeve','cuff','arm'):
        s=(ax-78)*.815+(y-393)*.58
        if k_=='arm' and d>15 and ax<280 and y>543:return {side+'Hand':1}
        return chain(s,[(side+'Shoulder',0,0),(side+'UpperArm',-28,20),(side+'LowerArm',96,128),(side+'Hand',210,232),(side+'Fingers',258,276)])
    if k_ in('apron','lining','keys'):k=.97*sm(y,572,730);l=sm(x,-30,30);return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if k_=='pelvis':k=.75*sm(y,605,672);l=sm(x,-18,18);return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if k_=='towel':k=.45*sm(y,600,700);return {'Hips':1-k,'RightUpperLeg':k}
    if k_=='pouch':return {'Hips':.85,'LeftUpperLeg':.15}
    if k_ in('belt','buckle','bow'):return {'Hips':1}
    if k_=='leg':return chain(y,[('Hips',0,0),(side+'UpperLeg',610,700),(side+'LowerLeg',800,850)])
    if k_=='fold':return {side+'LowerLeg':1}
    if k_=='boot':
        if y<975:return {side+'LowerLeg':1}
        if y<990 and d<14:return {side+'LowerLeg':.6,side+'Foot':.4}
        return chain(d,[(side+'Foot',0,0),(side+'Toes',30,55)])
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,1031-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in weights(P[vp[v.index]].name,x,y,d).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='Father_Outline';sc.collection.objects.link(ol)
nr=[v.normal.copy() for v in ol.data.vertices]
for v,n in zip(ol.data.vertices,nr):v.co+=n*SC*1.25
skipp={'lining','collar','neck'};b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part']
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
        setq(n+'UpperArm',[(Y,s*31*k),(X,e)]);setq(n+'LowerArm',[(Y,s*8*k),(X,-l)]);setq(n+'Hand',[(Y,s*4)])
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
F=[];n=10;an_=[2*np.pi*i/n for i in range(n)]
prof=[(47,895),(46.3,881),(48.5,880),(48,868),(45.6,867.5),(42.3,814),(44.3,813),(43.3,800),(40.6,799.5),(38.7,779)]
pt=lambda r,y,a:(r*np.sin(a),-r*np.cos(a),895-y);uvw=lambda r,y,a:(1203+r*np.sin(a)*.97,y+r/47*14*abs(np.cos(a)))
for (r0,y0),(r1,y1) in zip(prof,prof[1:]):
    for i in range(n):a,b=an_[i],2*np.pi*(i+1)/n;F.append(([pt(r0,y0,a),pt(r0,y0,b),pt(r1,y1,b),pt(r1,y1,a)],[uvw(r0,y0,a),uvw(r0,y0,b),uvw(r1,y1,b),uvw(r1,y1,a)]))
F.append(([pt(47,895,a) for a in an_[::-1]],[(1190,896)]*n));tu=lambda r,a:(1203+r*np.sin(a),781+r*.27*np.cos(a))
for i in range(n):
    a,b=an_[i],2*np.pi*(i+1)/n;F.append(([pt(38.7,779,a),pt(38.7,779,b),pt(31,779,b),pt(31,779,a)],[tu(37,a),tu(37,b),tu(33.5,b),tu(33.5,a)]))
    w=[(1190+4*(i%6),776),(1194+4*(i%6),776),(1194+4*(i%6),785),(1190+4*(i%6),785)];F.append(([pt(31,779,a),pt(31,779,b),pt(30,868,b),pt(30,868,a)],w))
F.append(([pt(30,868,a) for a in an_],[(1186,782)]*n))
ho=[(1239,795),(1272,794),(1284,815),(1285,830),(1277,863),(1245,881)];hi_=[(1239,808),(1263,806),(1274,822),(1275,831),(1270,857),(1245,867)]
for i in range(5):extrude(F,None,[ho[i],ho[i+1],hi_[i+1],hi_[i]],-6.5,6.5,1203,895,.12)
tank=prop('Tankard',F,'tankard.png',(1148,762,1292,915),.19/131,'tankard')
F=[]
def rng(cx,cy,ro_,ri,m,y0,y1,sx=1,st=0):
    q=[(np.sin(2*np.pi*i/m)*sx,-np.cos(2*np.pi*i/m)) for i in range(m)]
    for i in range(m):j=(i+1)%m;extrude(F,st,[(cx+ro_*q[i][0],cy+ro_*q[i][1]),(cx+ro_*q[j][0],cy+ro_*q[j][1]),(cx+ri*q[j][0],cy+ri*q[j][1]),(cx+ri*q[i][0],cy+ri*q[i][1])],y0,y1,1340,908)
rng(1339.5,813,27,22,8,-2,2,1,104);rng(1322,838.5,14,9,6,-4.5,-1,1,104);rng(1341,846,13.5,7.5,6,-7.5,-3.5,.8)
for q,a,b in(([(1346,832),(1353,826),(1364,829),(1370,842),(1358,853),(1350,850)],2,5),([(1315,850),(1322,853),(1304,898),(1298,895)],-5,-1),([(1312,879),(1321,883),(1315,898),(1306,894)],-4,-2),([(1335,857),(1343,857),(1342.5,907),(1336,907)],-7.5,-3.5),([(1343,885),(1353,885),(1353,901),(1343,901)],-6.5,-4.5),([(1358,852),(1364,848),(1379,891),(1373,893)],1.5,5.5),([(1371,873),(1381,870),(1386,883),(1376,887)],2.5,4.5)):extrude(F,None,q,a,b,1340,908)
keyo=prop('Keys',F,'keys.png',(1290,778,1394,912),.12/122,'keys')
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
J=[([ro,ob],'father',True),([ro,ob,ol],'father_outline',True),([ro,low],'father_120tris',True),([tank],'tankard',False),([keyo],'keys',False)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/father.blend')
