"""grey and textured studio renders of assassin_high.glb, to judge the real shape: python3 tools/clay.py OUT.png [tex] yaw,cy,height ..."""
import bpy,sys,os,math
R=os.path.dirname(os.path.abspath(__file__))+'/../';bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=R+'assassin_high.glb');sc=bpy.context.scene
A=sys.argv[2:];tex=A[0]=='tex';A=A[1:] if tex else A
for o in list(bpy.data.objects):
    if o.name.startswith('Icosphere'):bpy.data.objects.remove(o)
for m in bpy.data.materials:
    t=m.node_tree
    if not t:continue
    im=next((n for n in t.nodes if n.type=='TEX_IMAGE'),None);out=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL');p=t.nodes.new('ShaderNodeBsdfPrincipled');p.inputs['Roughness'].default_value=.65;p.inputs['Base Color'].default_value=(.45,.45,.45,1)
    if tex and im:t.links.new(im.outputs[0],p.inputs['Base Color'])
    t.links.new(p.outputs[0],out.inputs[0])
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.5,.52,.58,1);w.node_tree.nodes['Background'].inputs[1].default_value=.9 if tex else .35
cam=bpy.data.objects.new('c',bpy.data.cameras.new('c'));cam.data.type='ORTHO';sc.collection.objects.link(cam);sc.camera=cam;L=bpy.data.objects.new('l',bpy.data.lights.new('l','SUN'));L.data.energy=5 if tex else 3;L.data.angle=.1;sc.collection.objects.link(L)
sc.render.engine='CYCLES';sc.cycles.samples=12;sc.cycles.use_denoising=False;sc.render.threads_mode='FIXED';sc.render.threads=2;sc.render.resolution_x=620;sc.render.resolution_y=900;import numpy as np,cv2;o=[];sc.render.use_persistent_data=True
for v in A:
    y,cy,h=map(float,v.split(','));a=math.radians(y);cam.data.ortho_scale=h;cam.location=(math.sin(a)*5,-math.cos(a)*5,cy);cam.rotation_euler=(math.pi/2,0,a);L.rotation_euler=(math.radians(50),0,a-math.radians(40));sc.render.filepath=sys.argv[1]+'.t.png';bpy.ops.render.render(write_still=True);o.append(cv2.imread(sys.argv[1]+'.t.png'))
cv2.imwrite(sys.argv[1],np.hstack(o));os.remove(sys.argv[1]+'.t.png')
