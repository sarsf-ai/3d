"""builds every model of the void assassin: python3 src/build.py"""
import subprocess,pickle,tempfile,shutil,sys,os
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake,rig
from mathutils import Vector,Quaternion
OUT=os.path.abspath(geo.ROOT);SC=1.78/538.5;SIZE=int(os.environ.get('SIZE',2048));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(geo.GY-y)*SC))
P=geo.build();PL=geo.build_tiny();bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
# ---------------------------------------------------------------- mesh
def mesh(P,NAME):
    bm=bmesh.new();lp=bm.faces.layers.int.new('part');lv=bm.verts.layers.int.new('src');lo=bm.faces.layers.int.new('order');li=bm.faces.layers.int.new('inner');k=0
    for pi,p in enumerate(P):
        vs=[];fs=[]
        for i,v in enumerate(p.v):b=bm.verts.new(W(*v));b[lv]=i;vs.append(b)
        for f in p.f:
            for t in geo.tris(f):
                a=np.array([p.v[i] for i in t]);k+=1
                if np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))<1e-3:continue
                n=bm.faces.new([vs[i] for i in t]);n[lp]=pi;n[lo]=k-1;fs.append(n)
        if p.kind in('sheet','single'):
            aw=W(*p.away)
            for f in fs:
                f.normal_update();c=f.calc_center_median()-aw
                if p.name[:4]=='coat':c.z=0
                if f.normal.dot(c)<0:f.normal_flip()
            if p.kind=='sheet':
                for f in bmesh.ops.duplicate(bm,geom=fs+vs)['geom']:
                    if isinstance(f,bmesh.types.BMFace):f.normal_flip();f[li]=1
        else:
            bmesh.ops.recalc_face_normals(bm,faces=fs);cen=sum((f.calc_center_median()*f.calc_area() for f in fs),Vector())/sum(f.calc_area() for f in fs)
            if sum((f.calc_center_median()-cen).dot(f.normal)*f.calc_area() for f in fs)<0:
                for f in fs:f.normal_flip()
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    me=bpy.data.meshes.new(NAME);bm.to_mesh(me);bm.free();ob=bpy.data.objects.new(NAME,me);sc.collection.objects.link(ob);print('TRIS',NAME,len(me.polygons));return ob,me
def attr(me,n):return [a.value for a in me.attributes[n].data]
def make(P,NAME,size):
    ob,me=mesh(P,NAME);bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(angle_limit=np.deg2rad(60),island_margin=.002);bpy.ops.uv.average_islands_scale();bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=attr(me,'part');inn=attr(me,'inner');sf=dict(hood=1.5,void=.8,cowl=1.25,hand=1.5,pelvis=.4,arm=1.1,plate=1.2,jambiya=1.4,hidden=1.3,strap=1.2,dagger=1.5,buckle=1.5,spaulder=1.2)
    for f in me.polygons:
        for l in f.loop_indices:uv[l].uv*=sf.get(geo.base(P[part[f.index]]),1.)*(.5 if inn[f.index] else 1)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.select_all(action='SELECT');bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.002,shape_method='CONCAVE');bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=attr(me,'part');inn=attr(me,'inner');srcv=attr(me,'src');TR=[]
    for f in me.polygons:
        n=np.array(f.normal);N=np.array([np.array(me.vertices[i].normal)*.4+n*.6 for i in f.vertices]);TR.append((part[f.index],[srcv[i] for i in f.vertices],np.array([uv[l].uv for l in f.loop_indices]),np.c_[N[:,0],N[:,2],-N[:,1]],inn[f.index]))
    d=tempfile.mkdtemp();pickle.dump((P,TR,size),open(d+'/j','wb'));H=os.path.dirname(os.path.abspath(__file__));pr=subprocess.Popen([sys.executable,H+'/bake.py',d+'/j',d+'/t.npy'],cwd=H)
    def wait():
        if pr.wait():raise SystemExit('bake failed: '+NAME)
        t=np.load(d+'/t.npy');shutil.rmtree(d);return t
    return ob,me,wait
def mat(name,img,nearest=False):
    m=bpy.data.materials.new(name);m.use_nodes=True;m.use_backface_culling=True;t=m.node_tree;t.nodes.clear();o=t.nodes.new('ShaderNodeOutputMaterial');e=t.nodes.new('ShaderNodeBackground')
    if isinstance(img,str):i=t.nodes.new('ShaderNodeTexImage');i.image=bpy.data.images.load(OUT+'/textures/'+img);i.interpolation='Closest' if nearest else 'Linear';t.links.new(i.outputs[0],e.inputs[0])
    else:e.inputs[0].default_value=(*img,1)
    t.links.new(e.outputs[0],o.inputs[0]);return m
ob,me,hi=make(P,'Assassin',SIZE)
low,lme=mesh(PL,'Assassin_270');cols=bake.flat(PL);T=np.zeros((32,32,3),np.uint8);T[:]=(60,50,52);l=lme.uv_layers.new(name='UVMap')      # one texel per triangle
for f,k,q in zip(lme.polygons,attr(lme,'order'),attr(lme,'inner')):
    T[k//32,k%32]=cols[k];T[16+k//32,k%32]=cols[k]*.5      # lower half: the dark side of cloth
    for li in f.loop_indices:l.data[li].uv=((k%32+.5)/32,1-(k//32+.5+16*q)/32)
cv2.imwrite(OUT+'/textures/assassin_32.png',T);lme.materials.append(mat('Assassin_270_Mat','assassin_32.png',True))
cv2.imwrite(OUT+'/textures/assassin_2048.png',hi().astype(np.uint8));me.materials.append(mat('Assassin_Mat','assassin_2048.png'))
# ---------------------------------------------------------------- rig
arm=bpy.data.armatures.new('Assassin_Rig');ro=bpy.data.objects.new('Assassin_Rig',arm);sc.collection.objects.link(ro);bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
for n,p,h,t in rig.bones():
    b=arm.edit_bones.new(n);b.head=W(*h);b.tail=W(*t)
    if p:b.parent=arm.edit_bones[p];b.use_connect=(arm.edit_bones[p].tail-b.head).length<1e-6
bpy.ops.object.mode_set(mode='OBJECT')
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free();m=o.data;pa=attr(m,'part');sv=attr(m,'src');vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        p=P[vp[v.index]];ws=sorted(((b,w) for b,w in rig.weights(p.name,*p.v[sv[v.index]]).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='Assassin_Outline';sc.collection.objects.link(ol);b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part'];i_=b2.faces.layers.int['inner']
bmesh.ops.delete(b2,geom=[f for f in b2.faces if f[i_] or geo.base(P[f[l_]]) in('void','pelvis','buckle')],context='FACES');bmesh.ops.delete(b2,geom=[v for v in b2.verts if not v.link_faces],context='VERTS');b2.normal_update()
mv=[v.co+v.normal*SC*.95*min(v.calc_shell_factor(),1.3) for v in b2.verts]
for v,c in zip(b2.verts,mv):v.co=c
for f in b2.faces:f.normal_flip()
b2.to_mesh(ol.data);b2.free();ol.data.materials.clear();ol.data.materials.append(mat('Outline_Mat',(.006,.005,.007)));print('TRIS outline',len(ol.data.polygons))
for o in(ob,low,ol):
    skin(o,PL if o is low else P)
    for p in o.data.polygons:p.use_smooth=False
    for a in('part','src','order','inner'):o.data.attributes.remove(o.data.attributes[a])
# ---------------------------------------------------------------- props, traced from the item drawings; the grip is the origin, the blade points forward
def prop(name,img,origin,path,L,guard=None,ring=None):
    """path: (x, y, half width, half thickness) in sheet units; L: length in metres"""
    a=cv2.imread(geo.S+img+'.png',-1);h,w=a.shape[:2];VX=dict(shamshir=(797,468),jambiya=(866,502),dagger=(924,520))[img];m=bake.nd.binary_erosion(a[...,3]>0,iterations=7)
    cv2.imwrite(OUT+f'/textures/{img}.png',cv2.resize(bake.fill(a[...,:3].astype(np.float32),m),(256,512),interpolation=cv2.INTER_AREA));bm=bmesh.new();ul=bm.loops.layers.uv.new('UVMap');Q=np.array(path,float);s=L/(Q[:,1].max()-Q[:,1].min())
    def tube(pts):
        R=[]
        for i,q in enumerate(pts):
            t=pts[min(i+1,len(pts)-1),:2]-pts[max(i-1,0),:2];t/=np.hypot(*t);n=np.array((-t[1],t[0]));R.append([(*(q[:2]+n*q[2]*e),q[3]*z) for e,z in((1,0),(0,1),(-1,0),(0,-1))])
        for A,B in zip(R,R[1:]):
            for i in range(4):j=(i+1)%4;face([A[i],A[j],B[j],B[i]])
        face(R[0]);face(R[-1])
    def face(pt):
        v=[bm.verts.new((z*s,-(y-origin[1])*s,(origin[0]-x)*s)) for x,y,z in pt];f=bm.faces.new(v)
        for lo_,(x,y,z) in zip(f.loops,pt):lo_[ul].uv=((x-VX[0])*3/w,1-(y-VX[1])*3/h)
    tube(Q)
    if guard:tube(np.array(guard,float))
    if ring:
        cx,cy,r0,r1=ring;A=np.arange(9)*np.pi/4
        for a0,a1 in zip(A,A[1:]):
            g=lambda r,t,z:(cx+r*np.cos(t),cy+r*np.sin(t),z)
            for z in(-1.3,1.3):face([g(r0,a0,z),g(r0,a1,z),g(r1,a1,z),g(r1,a0,z)])
            face([g(r1,a0,-1.3),g(r1,a1,-1.3),g(r1,a1,1.3),g(r1,a0,1.3)]);face([g(r0,a0,-1.3),g(r0,a1,-1.3),g(r0,a1,1.3),g(r0,a0,1.3)])
    bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5);bmesh.ops.triangulate(bm,faces=bm.faces);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);me=bpy.data.meshes.new(name);bm.to_mesh(me);bm.free()
    me.materials.append(mat(name+'_Mat',img+'.png'));o=bpy.data.objects.new(name,me);sc.collection.objects.link(o);print('TRIS',name,len(me.polygons));return o
sh=prop('Shamshir','shamshir',(860,499),[(876,480,2,2),(871,479.5,6,3.2),(864,484,4.6,2.6),(861,498,4.6,2.4),(857.5,513,5,2.6),(856.5,522,6.3,1.6),(852,545,7,1.5),(846,575,7.3,1.4),(837,602,8.3,1.3),(823,627,9.2,1.1),(812,641,6,.8),(800.5,654,.3,.3)],.86,[(837.5,514.5,1.5,1.5),(841,515,3.6,2),(849,517.5,2.2,2),(857,518.5,6,3.4),(867,520,2.2,2),(874,521.5,3.6,2),(878,522,1.2,1.5)])
ja=prop('Jambiya','jambiya',(900,533),[(900,507.5,5,1.5),(900,513,10,3),(900,520,7,3),(900,533,4.6,2.6),(900,544,6.5,3),(900,548,12,4),(900,553,12,4),(899.5,566,10.5,3.4),(899,580,10,2.6),(895.5,596,8.8,2),(889,611,7,1.6),(880,622.5,4.5,1.1),(870,629.5,.3,.3)],.34)
dg=prop('ThrowingDagger','dagger',(938.5,548),[(938.5,536,4.5,1.8),(938.5,561.5,4.5,1.8),(938.3,568,9,2),(938.3,590,8,2),(938.3,608,5,1.4),(938.3,627.5,.2,.2)],.22,None,(938.5,530.8,3,7))
# ---------------------------------------------------------------- export
def to_pbr(m):
    t=m.node_tree;im=next((n for n in t.nodes if n.type=='TEX_IMAGE'),None);bg=next((n for n in t.nodes if n.type=='BACKGROUND'),None)
    if not bg:return
    p=t.nodes.new('ShaderNodeBsdfPrincipled');p.inputs['Roughness'].default_value=1
    if im:t.links.new(im.outputs[0],p.inputs['Base Color'])
    else:p.inputs['Base Color'].default_value=bg.inputs[0].default_value
    t.links.new(p.outputs[0],next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').inputs[0]);t.nodes.remove(bg)
def export(objs,path,anim=False,fbx=False):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:o.select_set(True)
    bpy.context.view_layer.objects.active=objs[0]
    if not fbx:bpy.ops.export_scene.gltf(filepath=path+'.glb',export_format='GLB',use_selection=True,export_animations=anim,export_animation_mode='NLA_TRACKS',export_yup=True,export_rest_position_armature=True);return
    for m in {m for o in objs if o.type=='MESH' for m in o.data.materials}:to_pbr(m)
    bpy.ops.export_scene.fbx(filepath=path+'.fbx',use_selection=True,add_leaf_bones=False,path_mode='COPY',embed_textures=True,bake_anim=False,mesh_smooth_type='FACE',apply_scale_options='FBX_SCALE_UNITS')
J=[([ro,ob],'assassin'),([ro,ob,ol],'assassin_outline'),([ro,low],'assassin_270tris'),([sh],'shamshir'),([ja],'jambiya'),([dg],'throwing_dagger')]
for o,n in J:export(o,f'{OUT}/{n}')
# joint test poses: only for checking the rig and for the viewer, never part of the delivered files
X,Y,Z=(1,0,0),(0,1,0),(0,0,1);ro.animation_data_create()
def setq(n,ad):
    pb=ro.pose.bones[n];r=pb.bone.matrix_local.to_quaternion();q=Quaternion()
    for ax,a in ad:q=Quaternion(ax,np.deg2rad(a))@q
    pb.rotation_quaternion=r.inverted()@q@r
def clip(name,D,drop=0):
    a=bpy.data.actions.new(name);ro.animation_data.action=a
    for f,k in((0,0),(20,1),(40,1),(60,0)):
        for pb in ro.pose.bones:pb.rotation_mode='QUATERNION';pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
        for n,ad in D.items():setq(n,[(ax,v*k) for ax,v in ad])
        b=ro.pose.bones['Hips'];b.location=b.bone.matrix_local.to_quaternion().inverted()@Vector((0,0,-drop*k))
        for pb in ro.pose.bones:pb.keyframe_insert('rotation_quaternion',frame=f);pb.keyframe_insert('location',frame=f)
    t=ro.animation_data.nla_tracks.new();t.name=name;t.strips.new(name,0,a);ro.animation_data.action=None;t.mute=True
sc.render.fps=30
def poses():
    ro.animation_data_create()
    clip('Arms',dict(LeftUpperArm=[(Y,-38)],LeftLowerArm=[(Y,-60)],LeftHand=[(Y,-15)],RightUpperArm=[(Y,-44)],RightLowerArm=[(X,-80)],RightFingers=[(Y,-50)],RightThumb=[(Y,-20)],Head=[(Z,35)],Chest=[(Z,10)]))
    clip('Crouch',dict(Hips=[(X,12)],Spine=[(X,12)],Head=[(X,-18)],LeftUpperLeg=[(X,-85)],LeftLowerLeg=[(X,95)],LeftFoot=[(X,-22)],RightUpperLeg=[(X,-20)],RightLowerLeg=[(X,80)],RightFoot=[(X,-5)],RightToes=[(X,-40)],LeftUpperArm=[(Y,35),(X,-25)],RightUpperArm=[(Y,-35),(X,20)],LeftLowerArm=[(X,-50)],RightLowerArm=[(X,-50)],Cape1=[(X,-12)],Cape2=[(X,-12)],Cape3=[(X,-10)]),.33)
    clip('Step',dict(LeftUpperLeg=[(X,-30)],RightUpperLeg=[(X,25)],RightLowerLeg=[(X,25)],LeftUpperArm=[(Y,35),(X,25)],RightUpperArm=[(Y,-35),(X,-25)],LeftLowerArm=[(X,-20)],RightLowerArm=[(X,-25)],Spine=[(Z,8)]))
def unpose():
    for t in list(ro.animation_data.nla_tracks):ro.animation_data.nla_tracks.remove(t)
    for a in list(bpy.data.actions):bpy.data.actions.remove(a)
    for pb in ro.pose.bones:pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
    ro.animation_data_clear()
poses()
for o,n in(([ro,ob,ol],''),([ro,ob],'_plain'),([ro,low],'_270')):export(o,geo.WORK+'rigtest'+n,True)
unpose()
for o,n in J:export(o,f'{OUT}/{n}',fbx=True)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/assassin.blend')
