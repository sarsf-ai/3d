"""signed volume of every mesh in the GLBs: negative means the faces point inwards"""
import os,sys,bpy,bmesh
R=os.path.dirname(os.path.abspath(__file__))+'/../';bad=0
for f in('assassin','assassin_outline','assassin_270tris','assassin_high','assassin_high_outline','shamshir','jambiya','throwing_dagger'):
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=R+f+'.glb')
    for o in bpy.data.objects:
        if o.type!="MESH" or o.name=="Icosphere":continue
        b=bmesh.new();b.from_mesh(o.data);v=b.calc_volume(signed=True);print(f,o.name,'%.6f'%v);bad|=(v<0)!=('Outline' in o.name)
sys.exit(int(bad))
