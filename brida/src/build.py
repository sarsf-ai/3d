import subprocess,pickle,tempfile,shutil,sys
import bpy,bmesh,numpy as np,cv2,sys,os,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import geo,bake
from mathutils import Vector,Quaternion,Matrix
OUT=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/..');SC=1.63/823.5;SIZE=int(os.environ.get('SIZE',2048))
W=lambda x,y,d:Vector((x*SC,-d*SC,(1030.5-y)*SC))
P=geo.build_hi();D={p.name:p for p in P}
# inner skirt lining (single-sided materials)
u=geo.Part('under');sk=np.array(D['skirt'].v).reshape(-1,16,3);u_=[[u.add(*q) for q in r] for r in(sk[-1],sk[-2],sk[5]*[.96,1,.96])]
u.loft(u_[1],u_[0]);u.loft(u_[2],u_[1]);u.f.append(tuple(u_[2]));P.append(u)
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
# ---------------------------------------------------------------- mesh
def make(P,NAME,size,low=False):
    bm=bmesh.new();lp=bm.faces.layers.int.new('part');lv=bm.verts.layers.int.new('src')
    for pi,p in enumerate(P):
        vs=[]
        used={i for f in p.f for i in f}
        for i,v in enumerate(p.v):
            b=bm.verts.new(W(*v));b[lv]=i;vs.append(b)
        fs=[]
        for f in p.f:
            for t in bake.tris(f):
                a=np.array([p.v[i] for i in t])
                if np.linalg.norm(np.cross(a[1]-a[0],a[2]-a[0]))<1e-3:continue
                n=bm.faces.new([vs[i] for i in t]);n[lp]=pi;fs.append(n)
        if p.name in('apron','bangs','hair','locks','strap','tails','under','skirt','belt','torso','neck') or p.kind=='back':
            for f in fs:
                f.normal_update();c=f.calc_center_median();n=f.normal
                want={'apron':Vector((0,-1,0)),'bangs':Vector((0,-1,0)),'hair':Vector((c.x,c.y,c.z-(1030.5-262)*SC)),'locks':Vector((0,-1,0)),'strap':Vector((0,-1,0)),'tails':Vector((0,1,-.3)),'bow':Vector((0,1,0))}.get(p.name)
                if p.name=='under':want=Vector((0,0,-1)) if abs(n.z)>.9 else Vector((-c.x,-c.y,0))
                elif want is None:want=Vector((c.x,c.y+8*SC,0))
                if p.name=='belt' and abs(n.z)>.75:   # top/bottom rims
                    yc=np.mean([p.v[v[lv]][1] for v in f.verts]);o=535+.25*c.x/SC-.12*c.y/SC;want=Vector((0,0,o-yc))
                if n.dot(want)<0:f.normal_flip()
        else:
            bmesh.ops.recalc_face_normals(bm,faces=fs)
            # check signed orientation against part centre
            cen=sum((f.calc_center_median()*f.calc_area() for f in fs),Vector())/sum(f.calc_area() for f in fs)
            if sum((f.calc_center_median()-cen).dot(f.normal)*f.calc_area() for f in fs)<0:
                for f in fs:f.normal_flip()
        if p.name=='hair':
            low_=[f for f in fs if f.calc_center_median().z<(1030.5-243)*SC]
            g=bmesh.ops.duplicate(bm,geom=low_+list({v for f in low_ for v in f.verts}))['geom']
            for f in g:
                if isinstance(f,bmesh.types.BMFace):f.normal_flip()
        if p.name in('tails','bangs'):
            g=bmesh.ops.duplicate(bm,geom=fs+vs)['geom']
            for f in g:
                if isinstance(f,bmesh.types.BMFace):f.normal_flip()
    bmesh.ops.delete(bm,geom=[v for v in bm.verts if not v.link_faces],context='VERTS')
    me=bpy.data.meshes.new(NAME);bm.to_mesh(me);bm.free();ob=bpy.data.objects.new(NAME,me);sc.collection.objects.link(ob)
    bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=ob;ob.select_set(True);print('TRIS',len(me.polygons))
    # ---------------------------------------------------------------- UV
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=np.deg2rad(76 if low else 62),island_margin=.002);bpy.ops.uv.average_islands_scale();bpy.ops.object.mode_set(mode='OBJECT')
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];srcv=[a.value for a in me.attributes['src'].data]
    sf={'head':2.1,'under':.1,'skirt':.62,'torso':.95,'apron':.95,'leg_R':.7,'shoe_R':.7,'arm_R':.75,'sleeve_R':.65,'pony':.7,'neck':.6,'locks':.6,'tie':.6,'tails':.6,'bow':.8} if low else {'head':1.55,'face':2.2,'bangs':1.5,'ear_L':1.2,'ear_R':1.2,'under':.15,'buckle':1.5,'pouch':1.15,'neck':.8,'shoe_L':.9,'shoe_R':.9}
    for f in me.polygons:
        k=sf.get(P[part[f.index]].name,1.)
        for l in f.loop_indices:uv[l].uv*=k
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.uv.select_all(action='SELECT')

    if low:   # shrink mirrored islands out of the way before packing
        bpy.ops.object.mode_set(mode='OBJECT');uv=me.uv_layers[0].data
        for f in me.polygons:
            if P[me.attributes['part'].data[f.index].value].name.endswith('_L'):
                for l in f.loop_indices:uv[l].uv=(0,0)
        for f in me.polygons:f.select=not P[me.attributes['part'].data[f.index].value].name.endswith('_L')
        bpy.ops.object.mode_set(mode='EDIT');bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True,scale=True,margin_method='FRACTION',margin=.009 if low else .0025,shape_method='CONCAVE');bpy.ops.object.mode_set(mode='OBJECT')
    # ---------------------------------------------------------------- bake
    if low:   # left limbs reuse right-limb texels
        F={};uv=me.uv_layers[0].data;nm={p.name:i for i,p in enumerate(P)}
        pp=[a.value for a in me.attributes['part'].data];sv=[a.value for a in me.attributes['src'].data]
        for f in me.polygons:F.setdefault(pp[f.index],[]).append(f)
        for a,i in nm.items():
            if a.endswith('_L'):
                for fl,fr in zip(F[i],F[nm[a[:-1]+'R']]):
                    q={sv[v]:uv[l].uv.copy() for v,l in zip(fr.vertices,fr.loop_indices)}
                    for v,l in zip(fl.vertices,fl.loop_indices):uv[l].uv=q[sv[v]]
    uv=me.uv_layers[0].data;part=[a.value for a in me.attributes['part'].data];srcv=[a.value for a in me.attributes['src'].data];TR=[]
    fnv=np.array([f.normal for f in me.polygons])
    for f in me.polygons:
        v=[srcv[i] for i in f.vertices];N=np.array([np.array(me.vertices[i].normal)*.5+fnv[f.index]*.5 for i in f.vertices])
        TR.append((part[f.index],v,np.array([uv[l].uv for l in f.loop_indices]),np.c_[N[:,0],N[:,2],-N[:,1]]))
    # bake in a worker process so both characters bake at the same time
    d=tempfile.mkdtemp();pickle.dump((P,TR,size),open(d+'/j','wb'))
    pr=subprocess.Popen([sys.executable,'-c',"import bpy,runpy,sys;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",os.path.dirname(os.path.abspath(__file__))+'/bake.py',d+'/j',d+'/t.npy'],cwd=os.path.dirname(os.path.abspath(__file__)),env={**os.environ,'PYTHONPATH':os.path.dirname(os.path.abspath(__file__))})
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
ob,me,hi=make(P,'Brida',SIZE);PL=geo.build_low();low,lme,lo=make(PL,'Brida_PS1',1024,True);tex=hi();ltex=lo();os.makedirs(OUT+'/textures',exist_ok=True);cv2.imwrite(OUT+'/textures/brida_2048.png',tex.astype(np.uint8));me.materials.append(mat('Brida_Mat','brida_2048.png'))
for n in(128,256):cv2.imwrite(OUT+f'/textures/brida_ps1_{n}.png',bake.ps1(ltex,n).astype(np.uint8))
lme.materials.append(mat('Brida_PS1_Mat','brida_ps1_128.png',True))
# ---------------------------------------------------------------- rig
arm=bpy.data.armatures.new('Brida_Rig');ro=bpy.data.objects.new('Brida_Rig',arm);sc.collection.objects.link(ro)
bpy.context.view_layer.objects.active=ro;bpy.ops.object.mode_set(mode='EDIT')
B=[('Hips',None,(0,535,8),(0,505,10)),('Spine','Hips',(0,505,10),(0,455,8)),('Chest','Spine',(0,455,8),(0,356,-4)),('Neck','Chest',(0,356,-4),(0,320,2)),('Head','Neck',(0,320,2),(0,208,2)),
   ('Ponytail1','Head',(0,277,-55),(0,315,-72)),('Ponytail2','Ponytail1',(0,315,-72),(0,370,-70)),('Ponytail3','Ponytail2',(0,370,-70),(0,448,-66))]
for s,k in((1,'Left'),(-1,'Right')):
    B+=[(k+'Shoulder','Chest',(s*18,372,-6),(s*62,385,-9)),(k+'UpperArm',k+'Shoulder',(s*62,385,-9),(s*169,463,-8)),(k+'LowerArm',k+'UpperArm',(s*169,463,-8),(s*252.5,525,7.5)),(k+'Hand',k+'LowerArm',(s*252.5,525,7.5),(s*282,548,12.5)),(k+'Fingers',k+'Hand',(s*282,548,12.5),(s*314,578,16)),
        (k+'UpperLeg','Hips',(s*38.5,560,9),(s*39.5,808,4)),(k+'LowerLeg',k+'UpperLeg',(s*39.5,808,4),(s*39,985,-7)),(k+'Foot',k+'LowerLeg',(s*39,985,-7),(s*42,1016,45)),(k+'Toes',k+'Foot',(s*42,1016,45),(s*42,1018,80))]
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
    side='Left' if x>0 else 'Right';ax=abs(x)
    if name in('head','face','hair','bangs','ear_L','ear_R','tie','locks'):return {'Head':1}
    if name=='neck':return chain(-y,[('Chest',0,0),('Neck',-356,-343),('Head',-335,-315)])
    if name=='pony':return chain(y,[('Head',0,0),('Ponytail1',268,292),('Ponytail2',305,335),('Ponytail3',360,395)])
    if name=='torso':
        w=chain(-y,[('Hips',0,0),('Spine',-512,-488),('Chest',-468,-440)]);k=sm(ax,38,66)*.45*(1-sm(y,385,425))
        w={a:b*(1-k) for a,b in w.items()};w[side+'Shoulder']=k;return w
    if name[:3] in('sle','arm'):
        s=(ax-62)*.808+(y-385)*.589;return chain(s,[(side+'Shoulder',0,0),(side+'UpperArm',-22,22),(side+'LowerArm',118,146),(side+'Hand',226,240),(side+'Fingers',268,284)]) if not(name[:3]=='arm' and d>14 and 252<ax<281 and y>531) else {side+'Hand':1}
    if name in('skirt','apron','under'):
        if y<512 and name=='skirt':return {'Hips':.5,'Spine':.5}
        k=.86*sm(y,530,705);l=sm(x,-48,48);return {'Hips':1-k,'LeftUpperLeg':k*l,'RightUpperLeg':k*(1-l)}
    if name=='pouch':return {'Hips':.85,'LeftUpperLeg':.15}
    if name in('belt','strap','buckle','bow','tails'):return {'Hips':1}
    if name[:3]=='leg':return chain(y,[(side+'UpperLeg',0,0),(side+'LowerLeg',790,826),(side+'Foot',975,992)])
    if name[:3]=='sho':return chain(d,[(side+'Foot',0,0),(side+'Toes',36,56)])
def skin(o,P):
    b=bmesh.new();b.from_mesh(o.data);bmesh.ops.delete(b,geom=[v for v in b.verts if not v.link_faces],context='VERTS');b.to_mesh(o.data);b.free()
    m=o.data;pa=[a.value for a in m.attributes['part'].data];vp={}
    for f in m.polygons:
        for i in f.vertices:vp[i]=pa[f.index]
    for v in m.vertices:
        x,y,d=v.co.x/SC,1030.5-v.co.z/SC,-v.co.y/SC
        ws=sorted(((b,w) for b,w in weights(P[vp[v.index]].name,x,y,d).items() if w>.004),key=lambda q:-q[1])[:4];t=sum(w for _,w in ws)
        for b,w in ws:(o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([v.index],w/t,'REPLACE')
    o.parent=ro;o.modifiers.new('Armature','ARMATURE').object=ro
# ---------------------------------------------------------------- LOD + outline
def tcount(o):return sum(len(p.vertices)-2 for p in o.data.polygons)
print('PS1 TRIS',tcount(low))
ol=ob.copy();ol.data=ob.data.copy();ol.name=ol.data.name='Brida_Outline';sc.collection.objects.link(ol)
nr=[v.normal.copy() for v in ol.data.vertices]
for v,n in zip(ol.data.vertices,nr):v.co+=n*SC*1.15
skipp={'bangs','under','tails','locks','strap'};b2=bmesh.new();b2.from_mesh(ol.data);l_=b2.faces.layers.int['part']
bmesh.ops.delete(b2,geom=[f for f in b2.faces if P[f[l_]].name in skipp],context='FACES')
bmesh.ops.delete(b2,geom=[v for v in b2.verts if not v.link_faces],context='VERTS')
for f in b2.faces:f.normal_flip()
b2.to_mesh(ol.data);ol.data.materials.clear();ol.data.materials.append(mat('Outline_Mat',(.008,.006,.006)))
for o in(ob,low,ol):
    skin(o,PL if o is low else P)
    for p in o.data.polygons:p.use_smooth=False
    for a in('part','src'):o.data.attributes.remove(o.data.attributes[a])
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
        setq(n+'UpperArm',[(Y,s*38*k),(X,e)]);setq(n+'LowerArm',[(Y,s*6*k),(X,-l)]);setq(n+'Hand',[(Y,s*4)])
def idle(t):
    b=np.sin(t);setq('Spine',[(X,.6*b)]);setq('Chest',[(X,-1.2*b)]);setq('Head',[(X,.9*b),(Z,1.5*np.sin(t+1))]);armsdown(1,(-1*b,-1*b),(9+b,9+b));hipz(-.0015+.0015*b)
    for i in(1,2,3):setq(f'Ponytail{i}',[(X,1.2*np.sin(t-.6*i))])
def gait(A,Kn,Ar,El,lean,bob):
    def fn(t):
        for n,ph in(('Left',0),('Right',np.pi)):
            s=np.sin(t+ph);kn=Kn*max(0,np.cos(t+ph))**1.3+4;setq(n+'UpperLeg',[(X,-A*s-A*.12)]);setq(n+'LowerLeg',[(X,kn)])
            setq(n+'Foot',[(X,-kn*.25-8*max(0,s)+14*max(0,-s))]);setq(n+'Toes',[(X,-14*max(0,-s))])
        s=np.sin(t);armsdown(1,(Ar*s,-Ar*s),(El-6*s,El+6*s));setq('Hips',[(Z,-5*s),(X,lean*.3)]);setq('Spine',[(Z,5*s),(X,lean*.7)]);setq('Chest',[(Z,4*s)]);setq('Head',[(Z,-4*s),(X,-lean*.8)])
        hipz(-bob+bob*np.cos(2*t))
        for i in(1,2,3):setq(f'Ponytail{i}',[(X,lean*.8+2.5*np.sin(2*t-.9*i)),(Y,3*np.sin(t-.7*i))])
    return fn
action('Idle',60,idle,4);action('Walk',30,gait(24,42,20,14,2,.010));action('Run',20,gait(33,85,34,62,9,.020))
for pb in ro.pose.bones:pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0)
# ---------------------------------------------------------------- props
def prop(name,V,F,UVpx,img,box,scale,mname):
    im=cv2.imread(geo.S+img,-1);m=im[...,3]>0;from scipy import ndimage as nd
    e=nd.binary_erosion(m,iterations=3)
    if name=='BeerMug':   # handle hole is background-coloured paper
        pass
    _,(iy,ix)=nd.distance_transform_edt(~e,return_indices=True);t=im[iy,ix][...,:3]
    t=cv2.resize(t,(256,256),interpolation=cv2.INTER_CUBIC);cv2.imwrite(OUT+f'/textures/{mname}.png',t)
    me=bpy.data.meshes.new(name);me.from_pydata([Vector(v)*scale for v in V],[],F);l=me.uv_layers.new(name='UVMap')
    for f in me.polygons:
        for li,q in zip(f.loop_indices,UVpx[f.index]):l.data[li].uv=((q[0]-box[0])/(box[2]-box[0]),1-(q[1]-box[1])/(box[3]-box[1]))
    b=bmesh.new();b.from_mesh(me);bmesh.ops.triangulate(b,faces=b.faces);b.to_mesh(me)
    me.materials.append(mat(name+'_Mat',mname+'.png'));o=bpy.data.objects.new(name,me);sc.collection.objects.link(o);print(name,'tris',len(me.polygons));return o
V=[];F=[];U=[];n=12
def pt(*v):V.append(v);return len(V)-1
# mug: x right, z up (sheet px, base y=928, axis x=1201)
prof=[(39,928,924),(41,919,912),(40,905,898),(40,860,858),(40,815,815),(40,797,800)]
rg=[[pt(r*np.sin(2*np.pi*i/n),-r*np.cos(2*np.pi*i/n),928-y) for i in range(n)] for r,y,_ in prof]
def mu(i,yy):
    a=(i%n)/n*360;a=a if a<=180 else a-360;a=abs(a) if abs(a)<=90 else 180-abs(a);s=1 if 0<(i%n)<n/2 else -1
    return (1201+s*a/90*37,yy)
for (A,pa_),(Bb,pb_) in zip(zip(rg,prof),zip(rg[1:],prof[1:])):
    for i in range(n):
        j=(i+1)%n;F.append((A[i],A[j],Bb[j],Bb[i]));U.append((mu(i,pa_[2]),mu(i+1,pa_[2]),mu(i+1,pb_[2]),mu(i,pb_[2])))
F.append(tuple(reversed(rg[0])));U.append([(1200,922)]*n)
top=[pt(38*np.sin(2*np.pi*i/n),-38*np.cos(2*np.pi*i/n),928-(787-4*(i%2))) for i in range(n)]
mid=[pt(22*np.sin(2*np.pi*i/n),-22*np.cos(2*np.pi*i/n),928-(776+3*((i+1)%2))) for i in range(n)];ct=pt(2,0,928-775)
fu=lambda r,i:(1200+r*np.sin(2*np.pi*i/n),788-r*.18*np.cos(2*np.pi*i/n))
for i in range(n):
    j=(i+1)%n
    F.append((rg[-1][i],rg[-1][j],top[j],top[i]));U.append((mu(i,800),mu(i+1,800),mu(i+1,793),mu(i,793)))
    F.append((top[i],top[j],mid[j],mid[i]));U.append((fu(30,i),fu(30,i+1),fu(18,i+1),fu(18,i)))
    F.append((mid[i],mid[j],ct));U.append((fu(18,i),fu(18,i+1),(1200,788)))
hp=[((1239,819),(1239,836)),((1262,818),(1259,830)),((1276,836),(1265,846)),((1277.5,862),(1265,860)),((1266,891),(1258,881)),((1239,906),(1239,890))]
hr=[[pt(o[0]-1201,-6,928-o[1]),pt(o[0]-1201,6,928-o[1]),pt(q[0]-1201,6,928-q[1]),pt(q[0]-1201,-6,928-q[1])] for o,q in hp]
for (A,(o,q)),(Bb,(o2,q2)) in zip(zip(hr,hp),zip(hr[1:],hp[1:])):
    ua=[o,o,q,q];ub=[o2,o2,q2,q2]
    for i in range(4):
        j=(i+1)%4;F.append((A[j],A[i],Bb[i],Bb[j]));U.append((ua[j],ua[i],ub[i],ub[j]))
mug=prop('BeerMug',V,F,U,'mug.png',(1150,765,1284,940),.2/155,'beer_mug')
V=[];F=[];U=[]
a=[pt(*q) for q in((-29,-10,0),(29,-10,0),(29,-10,84),(-29,-10,84),(-29,12,0),(29,12,0),(29,12,84),(-29,12,84))]
fr=[(1334,922),(1382,908),(1378,832),(1326,846)];sd=[(1314,912),(1331,922),(1324,862),(1313,858)]
F+=[(a[0],a[1],a[2],a[3]),(a[4],a[0],a[3],a[7]),(a[1],a[5],a[6],a[2]),(a[5],a[4],a[7],a[6]),(a[3],a[2],a[6],a[7]),(a[4],a[5],a[1],a[0])]
U+=[fr,sd,[sd[1],sd[0],sd[3],sd[2]],[(1340,905),(1375,895),(1375,886),(1340,893)],[(1330,846),(1374,834),(1368,832),(1322,843)],[(1334,922),(1378,908),(1376,900),(1332,912)]]
b=[pt(*q) for q in((-30.5,-13,85),(30.5,-13,85),(31,-15,50),(24,-15,41),(-24,-15,41),(-31,-15,50),(-30.5,12,86),(30.5,12,86))]
bu=[(1328,848),(1377,834),(1380,860),(1371,869),(1337,875),(1329,866)]
F+=[(b[5],b[4],b[3],b[2],b[1],b[0]),(b[0],b[1],b[7],b[6]),(b[2],b[7],b[1]),(b[5],b[0],b[6])];U+=[[bu[5],bu[4],bu[3],bu[2],bu[1],bu[0]],[bu[0],bu[1],(1369,831),(1323,842)],[(1378,858),(1372,834),(1377,836)],[(1330,862),(1329,850),(1326,848)]]
c=[pt(*q) for q in((-6,-18,26),(7,-18,26),(7,-18,57),(-6,-18,57),(-6,-12,26),(7,-12,26),(7,-12,57),(-6,-12,57))];cu=[(1354,889),(1364,886),(1363,868),(1351,871)]
F.append(tuple(c[:4]));U.append(cu)
for i in range(4):j=(i+1)%4;F.append((c[i],c[4+i],c[4+j],c[j]));U.append([cu[i],cu[i],cu[j],cu[j]])
for x0 in(-22,10):
    q=[(x0,x0+12,y,z) for y,z in((-6,85),(-3,106),(9,106),(12,60))];r=[[pt(u_,y,z),pt(v_,y,z)] for u_,v_,y,z in q];vv=[(836),(818),(815),(835)]
    for (A,ya),(Bb,yb) in zip(zip(r,vv),zip(r[1:],vv[1:])):F.append((A[0],A[1],Bb[1],Bb[0]));U.append([(1315,ya),(1321,ya),(1321,yb),(1314,yb)]);F.append((A[1],A[0],Bb[0],Bb[1]));U.append([(1321,ya),(1315,ya),(1314,yb),(1321,yb)])
pouch=prop('Pouch',V,F,U,'pouch.png',(1284,800,1392,932),.17/84,'pouch')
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
J=[([ro,ob],'brida',True),([ro,ob,ol],'brida_outline',True),([ro,low],'brida_ps1_810tris',True),([mug],'beer_mug',False),([pouch],'pouch',False)]
for o,n,a in J:export(o,n,a,fbx=False)
for o,n,a in J:export(o,n,a,glb=False)
bpy.ops.wm.save_as_mainfile(filepath=OUT+'/brida.blend')
json.dump({'tris':len(me.polygons),'ps1':tcount(low)},open(geo.WORK+'stats.json','w'))
