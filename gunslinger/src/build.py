"""builds every model of the veteran gunslinger: python3 src/build.py"""
import math,subprocess,pickle,tempfile,shutil,sys,os,json
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake,rig
from rig import SH,EL,WR,weights
from mathutils import Vector,Quaternion
OUT=os.path.abspath(geo.ROOT);SC=1.82/770.5;SIZE=int(os.environ.get('SIZE',4096));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(geo.GY-y)*SC))
P=geo.build();PG=geo.HELD['Right']
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
# ---------------------------------------------------------------- mesh
def mesh(P,NAME):
    bm=bmesh.new();lp=bm.faces.layers.int.new('part');lv=bm.verts.layers.int.new('src');li=bm.faces.layers.int.new('inner');
    for pi,p in enumerate(P):
        vs=[];fs=[]
        for i,v in enumerate(p.v):b=bm.verts.new(W(*v));b[lv]=i;vs.append(b)
        for f in p.f:
            for t in bake.tris(f):
                a=np.array([p.v[i] for i in t]);
                if np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))<1e-3:continue
                n=bm.faces.new([vs[i] for i in t]);n[lp]=pi;fs.append(n)
        if p.kind=='shell':      # open cloth: outside away from the body axis, inside added as flipped faces
            for f in fs:
                f.normal_update();c=f.calc_center_median();c=Vector((c.x,c.y-12*SC,0));c=c.normalized()+Vector((0,0,.5 if p.name=='poncho' else .1))
                if f.normal.dot(c)<0:f.normal_flip()
            for f in bmesh.ops.duplicate(bm,geom=fs+vs)['geom']:
                if isinstance(f,bmesh.types.BMFace):f.normal_flip();f[li]=1
        else:
            bmesh.ops.recalc_face_normals(bm,faces=fs);cen=sum((f.calc_center_median()*f.calc_area() for f in fs),Vector())/sum(f.calc_area() for f in fs)
            if sum((f.calc_center_median()-cen).dot(f.normal)*f.calc_area() for f in fs)<0:
                for f in fs:f.normal_flip()
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    me=bpy.data.meshes.new(NAME);bm.to_mesh(me);bm.free();ob=bpy.data.objects.new(NAME,me);sc.collection.objects.link(ob);print('TRIS',NAME,len(me.polygons));return ob,me
def make(P,NAME,size,O=()):
    ob,me=mesh(P,NAME);bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.smart_project(angle_limit=np.deg2rad(60),island_margin=.002);bpy.ops.uv.average_islands_scale();bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];inn=[a.value for a in me.attributes['inner'].data];sf={'head':2.5,'ear':2,'hat':1.4,'brim':1.2,'hand':2.1,'neck':1.6,'collar':1.6,'hair':1.4,'buckle':1.5,'pelvis':.8,'spur':1.2,'sleeve':1.35,'cuff':1.6,'round':1.3}
    for f in me.polygons:
        for l in f.loop_indices:uv[l].uv*=sf.get(geo.base(P[part[f.index]]),1.)*(.5 if inn[f.index] else 1)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.select_all(action='SELECT');bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.0025,shape_method='CONCAVE');bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];srcv=[a.value for a in me.attributes['src'].data];inn=[a.value for a in me.attributes['inner'].data];TR=[]
    for f in me.polygons:
        n=np.array(f.normal);N=np.array([np.array(me.vertices[i].normal)*.5+n*.5 for i in f.vertices]);TR.append((part[f.index],[srcv[i] for i in f.vertices],np.array([uv[l].uv for l in f.loop_indices]),np.c_[N[:,0],N[:,2],-N[:,1]],inn[f.index]))
    d=tempfile.mkdtemp();pickle.dump((P,TR,size,O),open(d+'/j','wb'));H=os.path.dirname(os.path.abspath(__file__));pr=subprocess.Popen([sys.executable,H+'/bake.py',d+'/j',d+'/t.npy'],cwd=H)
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
ob,me,hi=make(P,'Gunslinger',SIZE,geo.HELD['Right']+geo.HELD['Left']);rv,rme,ghi=make(PG,'Revolver',1024,P)
for m,h_,n in((me,hi,'gunslinger_4096'),(rme,ghi,'revolver_1024')):cv2.imwrite(OUT+f'/textures/{n}.png',h_().astype(np.uint8));m.materials.append(mat({'g':'Gunslinger_Mat','r':'Revolver_Mat'}[n[0]],n+'.png'))
# one revolver in each fist
bm=bmesh.new()
gs=[a.value for a in rme.attributes['src'].data];gp={}
for f in rme.polygons:
    for i in f.vertices:gp[i]=rme.attributes['part'].data[f.index].value
for sg,HG in((1,geo.HELD['Right']),(-1,geo.HELD['Left'])):
    b=bmesh.new();b.from_mesh(rme)
    for v in b.verts:v.co=W(*HG[gp[v.index]].v[gs[v.index]])
    if sg<0:
        for f in b.faces:f.normal_flip()
    t=bpy.data.meshes.new('t');b.to_mesh(t);b.free();bm.from_mesh(t)
gme=bpy.data.meshes.new('Gunslinger_Revolvers');bm.to_mesh(gme);bm.free();gme.materials.append(rme.materials[0]);go=bpy.data.objects.new('Gunslinger_Revolvers',gme);sc.collection.objects.link(go)
GP=[geo.prop(np.array(p.x)-(0,0,rig.WRIST['Right'][2]-1)) for p in PG]
for v in rme.vertices:q=GP[gp[v.index]][gs[v.index]];v.co=Vector((q[2]*SC,-q[0]*SC,q[1]*SC))      # loose prop: origin in the grip, barrel forward
rme.flip_normals()      # the axis change above is a reflection
# ---------------------------------------------------------------- rig (bone names match Brida's, so clips can be shared)
arm=bpy.data.armatures.new('Gunslinger_Rig');ro=bpy.data.objects.new('Gunslinger_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
B=[('Hips',None,(0,622,2),(0,580,3)),('Spine','Hips',(0,580,3),(0,500,-2)),('Chest','Spine',(0,500,-2),(0,384,-8)),('Neck','Chest',(0,384,-8),(0,342,-4)),('Head','Neck',(0,342,-4),(0,228,0))]
for s,k in((1,'Left'),(-1,'Right')):
    q=lambda v:(s*v[0],v[1],v[2])
    B+=[(k+'Shoulder','Chest',(s*20,384,-8),q(SH)),(k+'UpperArm',k+'Shoulder',q(SH),q(EL)),(k+'LowerArm',k+'UpperArm',q(EL),q(WR)),(k+'Hand',k+'LowerArm',q(WR),(s*292,595,-18)),
        (k+'UpperLeg','Hips',(s*44,634,0),(s*60,812,-7)),(k+'LowerLeg',k+'UpperLeg',(s*60,812,-7),(s*72,956,-22)),(k+'Foot',k+'LowerLeg',(s*72,956,-22),(s*84,990,34)),(k+'Toes',k+'Foot',(s*84,990,34),(s*92,992,74))]
for n,p,h,t in B:
    b=arm.edit_bones.new(n);b.head=W(*h);b.tail=W(*t)
    if p:b.parent=arm.edit_bones[p];b.use_connect=(arm.edit_bones[p].tail-b.head).length<1e-6
bpy.ops.object.mode_set(mode='OBJECT')
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;si=[a.value for a in m.attributes['src'].data];pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,geo.GY-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in ((geo.HELD['Left' if x>0 else 'Right'] if P is PG else P)[vp[v.index]].w[si[v.index]]).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
def hull(o,name,k,skip=()):
    ol=o.copy();ol.data=o.data.copy();ol.name=ol.data.name=name;sc.collection.objects.link(ol);b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int.get('part');li=b2.faces.layers.int.get('inner')
    bmesh.ops.delete(b2,geom=[f for f in b2.faces if f[li] or (skip and geo.base(P[f[l_]]) in skip)],context='FACES');bmesh.ops.delete(b2,geom=[v for v in b2.verts if not v.link_faces],context='VERTS');b2.normal_update()
    # the shell is grown in the signature pose and bound back, so the line keeps its width there
    ls=b2.verts.layers.int.get('src');pv={v:v.link_faces[0][l_] for v in b2.verts};src=[(geo.HELD['Left' if v.co.x>0 else 'Right'] if o is go else P)[pv[v]] for v in b2.verts]
    for v,p in zip(b2.verts,src):v.co=W(*p.x[v[ls]])
    b2.normal_update();q=[v.co+v.normal*SC*k*min(v.calc_shell_factor(),1.3) for v in b2.verts];u=rig.unpose([(c.x/SC,geo.GY-c.z/SC,-c.y/SC) for c in q],[p.w[v[ls]] for v,p in zip(b2.verts,src)])
    for v,c in zip(b2.verts,u):v.co=W(*c)
    for f in b2.faces:f.normal_flip()
    b2.to_mesh(ol.data);b2.free();ol.data.materials.clear();ol.data.materials.append(bpy.data.materials.get('Outline_Mat') or mat('Outline_Mat',(.008,.006,.006)));return ol
ol=hull(ob,'Gunslinger_Outline',1.8,('neck','pelvis','buckle','hplate','lock','burn','ear'));og=hull(go,'Revolvers_Outline',1.)
for o in(ob,ol,go,og):
    skin(o,PG if o in(go,og) else P)
for o in(ob,ol,go,og,rv):
    for p in o.data.polygons:p.use_smooth=False
    for a in('part','src','inner'):o.data.attributes.remove(o.data.attributes[a])
# ---------------------------------------------------------------- animation (30fps)
sc.render.fps=30;ro.animation_data_create()
def setq(n,axis_deg):
    pb=ro.pose.bones[n];r=pb.bone.matrix_local.to_quaternion();q=Quaternion()
    for ax,a in axis_deg:q=Quaternion(ax,np.deg2rad(a))@q
    pb.rotation_mode='QUATERNION';pb.rotation_quaternion=r.inverted()@q@r
X,Y,Z=(1,0,0),(0,1,0),(0,0,1);FWD=Vector((0,-1,0))
def delta(b):
    """armature-space rotation of a bone away from its rest pose"""
    r=b.bone.matrix_local.to_quaternion();q=r@b.rotation_quaternion@r.inverted();return delta(b.parent)@q if b.parent else q
def frame(a,n):
    from mathutils import Matrix
    a=Vector(a).normalized();n=Vector(n);n=(n-a*n.dot(a)).normalized();return Matrix((a,n,a.cross(n))).transposed()
def aim(n,dr,nor):
    """points a bone along dr; what faced forward in the A-pose faces nor"""
    b=ro.pose.bones[n];b.rotation_mode='QUATERNION';r=b.bone.matrix_local.to_quaternion();rest=frame(b.bone.tail_local-b.bone.head_local,FWD);t=(frame(dr,nor)@rest.transposed()).to_quaternion();b.rotation_quaternion=r.inverted()@(delta(b.parent).inverted()@t)@r
D3=lambda x,y,d:Vector((x,-d,-y))      # sheet direction -> Blender direction
def crossed():
    for k in('Left','Right'):
        for n,dr,nor in rig.arm_pose(k):aim(k+n,D3(*dr),D3(*nor))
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
def arms(t,A,El,out=.2):
    """arms at the sides, revolvers held low and forward"""
    for s,k,ph in((1,'Left',0),(-1,'Right',np.pi)):
        w=np.deg2rad(A*np.sin(t+ph)+4);e=w+np.deg2rad(El+A*.25*np.sin(t+ph));o=Vector((s,0,0));dr=lambda q,h:Vector((s*h,-math.sin(q),-math.cos(q)))
        aim(k+'UpperArm',dr(w,out),FWD+o*.8);aim(k+'LowerArm',dr(e,out*.3),o+FWD*.3);aim(k+'Hand',dr(e+.1,out*.1),o+FWD*.1)
crossed();XQ={b.name:b.rotation_quaternion.copy() for b in ro.pose.bones if b.name[-3:]=='Arm' or b.name[-4:]=='Hand'}
def hold():
    for n,q in XQ.items():ro.pose.bones[n].rotation_quaternion=q
def idle(t):
    hold();b=np.sin(t);setq('Spine',[(X,.5*b)]);setq('Chest',[(X,-1.1*b)]);setq('Neck',[(X,.3*b)]);setq('Head',[(X,.5*b),(Z,1.2*np.sin(t+1))]);hipz(-.0012+.0012*b)
def gait(A,Kn,Ar,El,lean,bob):
    def fn(t):
        for n,ph in(('Left',0),('Right',np.pi)):
            s=np.sin(t+ph);kn=Kn*max(0,np.cos(t+ph))**1.3+4;setq(n+'UpperLeg',[(X,-A*s-A*.12)]);setq(n+'LowerLeg',[(X,kn)])
            setq(n+'Foot',[(X,-kn*.25-8*max(0,s)+14*max(0,-s))]);setq(n+'Toes',[(X,-14*max(0,-s))])
        s=np.sin(t);setq('Hips',[(Z,-5*s),(X,lean*.3)]);setq('Spine',[(Z,5*s),(X,lean*.7)]);setq('Chest',[(Z,4*s)]);setq('Head',[(Z,-4*s),(X,-lean*.8)]);arms(t,Ar,El)
        hipz(-bob+bob*np.cos(2*t))
    return fn
action('Idle',72,idle,4);action('Walk',32,gait(20,36,12,62,2,.010));action('Run',20,gait(31,80,26,76,9,.020));action('APose',2,lambda t:None)
for pb in ro.pose.bones:pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
hold()      # files open in the signature pose; the bind pose stays the A-pose
# ---------------------------------------------------------------- export
def to_pbr(m):
    t=m.node_tree;im=next((n for n in t.nodes if n.type=='TEX_IMAGE'),None);bg=next((n for n in t.nodes if n.type=='BACKGROUND'),None)
    if not bg:return
    p=t.nodes.new('ShaderNodeBsdfPrincipled');p.inputs['Roughness'].default_value=1
    if im:t.links.new(im.outputs[0],p.inputs['Base Color'])
    else:p.inputs['Base Color'].default_value=bg.inputs[0].default_value
    t.links.new(p.outputs[0],next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').inputs[0]);t.nodes.remove(bg)
def export(objs,name,anim=True,fbx=True,glb=True):
    hold()
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:o.select_set(True)
    bpy.context.view_layer.objects.active=objs[0]
    if glb:bpy.ops.export_scene.gltf(filepath=f'{OUT}/{name}.glb',export_format='GLB',use_selection=True,export_animations=anim,export_animation_mode='NLA_TRACKS',export_yup=True,export_rest_position_armature=False)
    if fbx:
        for m in {m for o in objs if o.type=='MESH' for m in o.data.materials}:to_pbr(m)
        for t in (ro.animation_data.nla_tracks if anim else []):t.mute=False
        bpy.ops.export_scene.fbx(filepath=f'{OUT}/{name}.fbx',use_selection=True,add_leaf_bones=False,path_mode='COPY',embed_textures=True,bake_anim=anim,bake_anim_use_nla_strips=True,bake_anim_use_all_actions=False,mesh_smooth_type='FACE',apply_scale_options='FBX_SCALE_UNITS')
        for t in (ro.animation_data.nla_tracks if anim else []):t.mute=True
J=[([ro,ob,go],'gunslinger',True),([ro,ob,go,ol,og],'gunslinger_outline',True),([rv],'revolver',False)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/gunslinger.blend')
