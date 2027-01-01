"""re-imports every FBX and prints what an engine would see"""
import bpy,os
R=os.path.dirname(os.path.abspath(__file__))+'/../'
for f in('assassin','assassin_outline','assassin_270tris','assassin_high','assassin_high_outline','shamshir','jambiya','throwing_dagger'):
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.fbx(filepath=R+f+'.fbx');M=[o for o in bpy.data.objects if o.type=='MESH']
    print('FBX',f,[(o.name,len(o.data.polygons),[round(d,2) for d in o.dimensions],len(o.vertex_groups),sum(not v.groups for v in o.data.vertices)) for o in M],[a.name for a in bpy.data.actions],[(i.name,tuple(i.size)) for i in bpy.data.images])
