"""builds every model of the wolf pup: python3 src/build.py"""
import math,subprocess,pickle,tempfile,shutil,sys,os,json
import bpy,bmesh,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pup as geo
from pup import WB as bake
from mathutils import Vector,Quaternion
# scale: 50cm to the ear tips
OUT=os.path.abspath(geo.ROOT);SC=.5/295;SIZE=int(os.environ.get('SIZE',2048));os.makedirs(OUT+'/textures',exist_ok=True)
W=lambda x,y,d:Vector((x*SC,-d*SC,(968.5-y)*SC))
P=geo.build()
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
        if p.kind=='card':      # fern leaves are seen from both sides
            for f in bmesh.ops.duplicate(bm,geom=fs+vs)['geom']:
                if isinstance(f,bmesh.types.BMFace):f.normal_flip()
        elif p.kind=='up':
            for f in fs:
                f.normal_update()
                if f.normal.z<0:f.normal_flip()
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
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];sf={'head':1.9,'nose':1.3,'ear_R':1.1,'ear_L':1.1}
    for f in me.polygons:
        for l in f.loop_indices:uv[l].uv*=sf.get(P[part[f.index]].name,1.)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.select_all(action='SELECT');bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.0025,shape_method='CONCAVE');bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];srcv=[a.value for a in me.attributes['src'].data];TR=[]
    for f in me.polygons:
        n=np.array(f.normal);N=np.array([np.array(me.vertices[i].normal)*.5+n*.5 for i in f.vertices]);TR.append((part[f.index],[srcv[i] for i in f.vertices],np.array([uv[l].uv for l in f.loop_indices]),np.c_[N[:,0],N[:,2],-N[:,1]]))
    return ob,me,geo.bake(P,TR,size)
def mat(name,img,nearest=False):
    m=bpy.data.materials.new(name);m.use_nodes=True;m.use_backface_culling=True;t=m.node_tree;t.nodes.clear()
    o=t.nodes.new('ShaderNodeOutputMaterial');e=t.nodes.new('ShaderNodeBackground')
    if isinstance(img,str):
        i=t.nodes.new('ShaderNodeTexImage');i.image=bpy.data.images.load(OUT+'/textures/'+img);i.interpolation='Closest' if nearest else 'Linear';t.links.new(i.outputs[0],e.inputs[0])
    else:e.inputs[0].default_value=(*img,1)
    t.links.new(e.outputs[0],o.inputs[0]);return m
ob,me,hi=make(P,'WolfPup',SIZE)
cv2.imwrite(OUT+'/textures/wolf_pup_2048.png',hi.astype(np.uint8));me.materials.append(mat('WolfPup_Mat','wolf_pup_2048.png'))
# ---------------------------------------------------------------- rig
arm=bpy.data.armatures.new('WolfPup_Rig');ro=bpy.data.objects.new('WolfPup_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
Q=lambda x,u,d:(x,968.5-u,d)
B=[('Hips',None,Q(0,118,-70),Q(0,122,-40)),('Spine','Hips',Q(0,122,-40),Q(0,122,5)),('Chest','Spine',Q(0,122,5),Q(0,138,56)),('Neck','Chest',Q(0,138,56),Q(0,176,82)),('Head','Neck',Q(0,176,82),Q(0,205,150)),
   ('Tail1','Hips',Q(0,122,-86),Q(0,130,-118)),('Tail2','Tail1',Q(0,130,-118),Q(0,154,-152)),('Tail3','Tail2',Q(0,154,-152),Q(0,206,-177))]
FL=dict(root=Q(30,112,50),mid=Q(30,78,38),ank=Q(30,34,46),toe=Q(30,14,58),tip=Q(30,6,78));HL=dict(root=Q(28,108,-64),mid=Q(31,70,-50),ank=Q(31,42,-84),toe=Q(30,14,-74),tip=Q(30,6,-50))
for s,k in((1,'Left'),(-1,'Right')):
    q=lambda v:(s*v[0],v[1],v[2])
    B+=[(k+'Ear','Head',(s*50,968.5-246,84),(s*58,968.5-293,84)),(k+'Shoulder','Chest',(s*24,968.5-146,40),q(FL['root']))]
    for D,par,ns in((FL,k+'Shoulder',('UpperArm','LowerArm','Hand','Fingers')),(HL,'Hips',('UpperLeg','LowerLeg','Foot','Toes'))):
        for n,a,b in zip(ns,('root','mid','ank','toe'),('mid','ank','toe','tip')):B.append((k+n,par,q(D[a]),q(D[b])));par=k+n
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
def trunk(u,d):return chain(d+.35*(u-120),[('Hips',0,0),('Spine',-52,-24),('Chest',-8,22),('Neck',62,92),('Head',100,122)])
def mixw(a,b,k):return {n:a.get(n,0)*(1-k)+b.get(n,0)*k for n in {*a,*b}}
def weights(name,x,y,d):
    u=968.5-y;side='Left' if name[-2:]=='_L' else 'Right';k_=name.split('_')[0]
    if k_ in('head','nose'):return {'Head':1}
    if k_=='ear':return chain(u,[('Head',0,0),(side+'Ear',240,262)])
    if k_ in('body','fern'):return trunk(u,d)
    if k_=='foreleg':return mixw(trunk(u,min(d,40)),chain(-u,[(side+'Shoulder',0,0),(side+'UpperArm',-120,-98),(side+'LowerArm',-86,-68),(side+'Hand',-40,-28),(side+'Fingers',-22,-14)]),sm(-u,-130,-106))
    if k_=='hindleg':return chain(-u,[('Hips',0,0),(side+'UpperLeg',-124,-98),(side+'LowerLeg',-92,-50),(side+'Foot',-48,-34),(side+'Toes',-22,-12)])
    if k_=='forepaw':return {side+'Fingers':1}
    if k_=='hindpaw':return {side+'Toes':1}
    if k_=='tail':return chain(-d+.4*(u-124),[('Hips',0,0),('Tail1',84,104),('Tail2',116,142),('Tail3',154,182)])
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,968.5-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in weights(P[vp[v.index]].name,x,y,d).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- outline hull
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='WolfPup_Outline';sc.collection.objects.link(ol)
nr=[v.normal.copy() for v in ol.data.vertices]
for v,n in zip(ol.data.vertices,nr):v.co+=n*SC*.75
skipp={'fern'};b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part']
bmesh.ops.delete(b2,geom=[f for f in b2.faces if P[f[l_]].name in skipp],context='FACES')
bmesh.ops.delete(b2,geom=[v for v in b2.verts if not v.link_faces],context='VERTS')
for f in b2.faces:f.normal_flip()
b2.to_mesh(ol.data);ol.data.materials.clear();ol.data.materials.append(mat('Outline_Mat',(.008,.006,.006)))
for o in(ob,ol):
    skin(o,P)
    for p in o.data.polygons:p.use_smooth=False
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
# legs: feet are placed first, then the joints are solved in the side plane. Points are (forward, up) in metres; + pitch turns the nose down
pt=lambda v:np.array((v[2]*SC,(968.5-v[1])*SC))
def rot(v,a):a=np.deg2rad(a);return np.array((v[0]*np.cos(a)+v[1]*np.sin(a),-v[0]*np.sin(a)+v[1]*np.cos(a)))
ang=lambda v:np.degrees(np.arctan2(v[1],v[0]))
def solve(D,root,trunkpitch,toe,meta,paw):
    """root: moved leg root, toe: wanted toe joint, meta/paw: world pitch of foot and toes -> local pitch of the four bones"""
    r,m,a,t=[pt(D[k]) for k in('root','mid','ank','toe')];an=toe-rot(t-a,meta);l1,l2=np.linalg.norm(m-r),np.linalg.norm(a-m);v=an-root;L=np.clip(np.linalg.norm(v),abs(l1-l2)*1.05,(l1+l2)*.998)
    sg=np.sign((m-r)[0]*(a-r)[1]-(m-r)[1]*(a-r)[0]);c=np.degrees(np.arccos((l1*l1+L*L-l2*l2)/(2*l1*L)));u=ang(v)-sg*c;mid=root+l1*np.array((np.cos(np.deg2rad(u)),np.sin(np.deg2rad(u))));w=ang(an-mid)
    wr=lambda z:(z+180)%360-180;p1=wr(ang(m-r)-u);p2=wr(ang(a-m)-w);return p1-trunkpitch,wr(p2-p1),wr(meta-p2),paw-meta
def foot(ph,S,D,lift,fold,push):
    """phase -> toe offset (forward, up), foot pitch, toe pitch"""
    ph%=1
    if ph<D:u=ph/D;k=max(0,(u-.72)/.28);return S*(.5-u),0.,push*k*k,0.
    u=(ph-D)/(1-D);e=u*u*(3-2*u);b=np.sin(np.pi*u);pw=(push+18)*(1-u)**2*min(1,u*8)+fold*.9*np.sin(np.pi*min(1,u*1.12))**1.4;return S*(-.5+e),max(lift*b**.9,.05*np.sin(np.deg2rad(pw))-.012*min(1,pw/20)),push*(1-u)**2+fold*np.sin(np.pi*min(1,u*1.12))**1.2,pw      # never lets the claws dip into the ground
def pose(t,off,hp,sp,chp,legs):
    """hips offset, pitches of hips, spine and chest (each added to the one before), leg parameters"""
    H,S_,C=[pt(v) for v in(Q(0,118,-70),Q(0,122,-40),Q(0,122,5))];h=H+np.array(off);b=ro.pose.bones['Hips'];b.location=b.bone.matrix_local.to_quaternion().inverted()@Vector((0,-off[0],off[1]))
    setq('Hips',[(X,hp)]);setq('Spine',[(X,sp)]);setq('Chest',[(X,chp)]);s=h+rot(S_-H,hp);c=s+rot(C-S_,hp+sp);tc=hp+sp+chp
    for side in('Left','Right'):
        for D,base,o_,tp,ns,key in((FL,c,C,tc,('UpperArm','LowerArm','Hand','Fingers'),'F'),(HL,h,H,hp,('UpperLeg','LowerLeg','Foot','Toes'),'H')):
            dx,dy,me_,pw=legs[side[0]+key];sw=0
            if key=='F':sw=-dx*70;R0=pt(Q(0,146,40));root=base+rot(R0-o_,tp)+rot(pt(D['root'])-R0,tp+sw);setq(side+'Shoulder',[(X,sw)])
            else:root=base+rot(pt(D['root'])-o_,tp)
            q=solve(D,root,tp+sw,pt(D['toe'])+np.array((dx,dy)),me_,pw)
            for n,a_ in zip(ns,q):setq(side+n,[(X,a_)])
    return tc
def tail(a,b):
    for i,(u,w) in enumerate(zip(a,b)):setq('Tail%d'%(i+1),[(X,u),(Z,w)])
STAND={k:(0,0,0,0) for k in('LF','RF','LH','RH')}
def idle(t):
    b=np.sin(2*t);tl=np.sin(t-.6);tilt=16*np.sign(tl)*abs(tl)**.6*(1 if tl>0 else .15);tc=pose(t,(0,-.0015+.0015*b),.4*b,.5*b,-1.2*b,STAND)      # curious head tilt and a wagging tail
    setq('Neck',[(X,2*b),(Y,.3*tilt)]);setq('Head',[(X,-2*b),(Y,.7*tilt),(Z,.35*tilt)]);tail((0,2*b,2*b),[w*np.sin(6*t-k*.7) for k,w in enumerate((13,11,9))])
    e=max(0,np.sin(5*t))**8;setq('LeftEar',[(X,-10*e)]);setq('RightEar',[(X,-10*max(0,np.sin(5*t+2.4))**8)])
def gait(S,D,lift,fold,push,ph,off,hp,sp,chp,neck,tl,jaw=0,ear=0):
    def fn(t):
        u=t/(2*np.pi);L={}
        for k,p in ph.items():
            f_=foot(u+p,S,D,lift*(1. if k[1]=='F' else .8),fold[0] if k[1]=='F' else fold[1],push);L[k]=f_
        tc=pose(t,off(t),hp(t),sp(t),chp(t),L);n_,h_=neck(t);setq('Neck',[(X,n_)]);setq('Head',[(X,h_)]);a,b=tl(t);tail(a,b)
        for s in('Left','Right'):setq(s+'Ear',[(X,ear)])
    return fn
c_,s_=np.cos,np.sin
action('Idle',90,idle,2)
action('Walk',22,gait(.115,.62,.026,(50,26),20,dict(LH=0,LF=.75,RH=.5,RF=.25),lambda t:(0,-.006+.004*c_(2*t)),lambda t:1.5*s_(2*t),lambda t:-1.5*s_(2*t),lambda t:1.2*s_(2*t+1),lambda t:(3+3*s_(2*t),-2-2*s_(2*t)),lambda t:((2*s_(2*t),3*s_(2*t-.6),3*s_(2*t-1.2)),[11*s_(2*t-k*.7) for k in range(3)])),1)
action('Run',12,gait(.20,.34,.042,(66,38),28,dict(RH=0,LH=.94,RF=.52,LF=.45),lambda t:(0,-.006+.02*c_(t-2.4)),lambda t:11*s_(t+.5),lambda t:-13*s_(t+.9),lambda t:-7*s_(t+.9),lambda t:(5+7*s_(t+.6),-5+4*s_(t+.6)),lambda t:((-8+12*s_(t),12*s_(t-.7),12*s_(t-1.4)),(0,0,0)),ear=-16),1)
for pb in ro.pose.bones:pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
for o in(ob,ol):
    for a in('part','src','order'):o.data.attributes.remove(o.data.attributes[a])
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
J=[([ro,ob],'wolf_pup',True),([ro,ob,ol],'wolf_pup_outline',True)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=OUT+'/wolf_pup.blend')
